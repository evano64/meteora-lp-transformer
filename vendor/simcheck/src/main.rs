//! Execute de vraies operations DLMM sur le programme deploye (ELF on-chain) dans
//! LiteSVM, a partir d'un snapshot de pool mainnet :
//!   - mode `swaps`     : suite de swaps, etat brut avant/apres ;
//!   - mode `positions` : position + depot Spot + swaps + claim_fee + retrait total.
//! Les etats sont exportes en JSON (comptes bruts base64) pour comparaison avec
//! le simulateur Python.

use base64::{engine::general_purpose::STANDARD as B64, Engine};
use litesvm::LiteSVM;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use solana_sdk::{
    account::Account,
    clock::Clock,
    compute_budget::ComputeBudgetInstruction,
    instruction::{AccountMeta, Instruction},
    pubkey::Pubkey,
    signature::{Keypair, Signer},
    transaction::{Transaction, VersionedTransaction},
};
use std::str::FromStr;

const DLMM: &str = "LBUZKhRxPF3XUpBCjp4YzTKgLccjZhTSDM9YuVaPwxo";
const TOKEN: &str = "TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA";
const MEMO: &str = "MemoSq4gqABAXKb96qnH8TysNcWxMyWCqXgDLGmfcHr";
const NATIVE_MINT: &str = "So11111111111111111111111111111111111111112";
const SYSTEM: &str = "11111111111111111111111111111111";
const TOKEN_ACCOUNT_LEN: usize = 165;

fn pk(text: &str) -> Pubkey {
    Pubkey::from_str(text).unwrap()
}

fn discriminator(name: &str) -> Vec<u8> {
    let hash = Sha256::digest(format!("global:{name}").as_bytes());
    hash[..8].to_vec()
}

fn token_account_data(mint: &Pubkey, owner: &Pubkey, amount: u64, native_rent: Option<u64>) -> Vec<u8> {
    let mut data = vec![0u8; TOKEN_ACCOUNT_LEN];
    data[0..32].copy_from_slice(mint.as_ref());
    data[32..64].copy_from_slice(owner.as_ref());
    data[64..72].copy_from_slice(&amount.to_le_bytes());
    data[108] = 1;
    if let Some(rent) = native_rent {
        data[109..113].copy_from_slice(&1u32.to_le_bytes());
        data[113..121].copy_from_slice(&rent.to_le_bytes());
    }
    data
}

fn token_amount(account: &Account) -> u64 {
    u64::from_le_bytes(account.data[64..72].try_into().unwrap())
}

fn mint_decimals(account: &Account) -> u8 {
    account.data[44]
}

fn event_authority() -> Pubkey {
    Pubkey::find_program_address(&[b"__event_authority"], &pk(DLMM)).0
}

struct Harness {
    svm: LiteSVM,
    snapshot: Value,
    pool: Pubkey,
    mint_x: Pubkey,
    mint_y: Pubkey,
    reserve_x: Pubkey,
    reserve_y: Pubkey,
    oracle: Pubkey,
    active_id: i32,
    timestamp: i64,
    indices: Vec<i64>,
    arrays: Vec<Pubkey>,
    user: Keypair,
    user_x: Pubkey,
    user_y: Pubkey,
}

impl Harness {
    fn load(snapshot_dir: &str) -> Harness {
        let snapshot: Value = serde_json::from_str(&std::fs::read_to_string(format!("{snapshot_dir}/snapshot.json")).unwrap()).unwrap();
        let mut svm = LiteSVM::new();
        svm.add_program_from_file(pk(DLMM), std::path::Path::new(snapshot_dir).join("program.so")).unwrap();

        for (address, info) in snapshot["accounts"].as_object().unwrap() {
            let data = B64.decode(info["data"].as_str().unwrap()).unwrap();
            let owner = pk(info["owner"].as_str().unwrap());
            let lamports = info["lamports"].as_u64().unwrap();
            svm.set_account(pk(address), Account { lamports, data, owner, executable: false, rent_epoch: 0 }).unwrap();
        }

        let pool = pk(snapshot["pool"].as_str().unwrap());
        let mint_x = pk(snapshot["token_x_mint"].as_str().unwrap());
        let mint_y = pk(snapshot["token_y_mint"].as_str().unwrap());
        let reserve_x = pk(snapshot["reserve_x"].as_str().unwrap());
        let reserve_y = pk(snapshot["reserve_y"].as_str().unwrap());
        let oracle = pk(snapshot["oracle"].as_str().unwrap());
        let active_id = snapshot["active_id"].as_i64().unwrap() as i32;
        let timestamp = snapshot["timestamp"].as_i64().unwrap();
        let indices: Vec<i64> = snapshot["bin_array_indices"].as_array().unwrap().iter().map(|v| v.as_i64().unwrap()).collect();
        let arrays: Vec<Pubkey> = snapshot["bin_arrays"].as_array().unwrap().iter().map(|v| pk(v.as_str().unwrap())).collect();

        let user = Keypair::new();
        svm.airdrop(&user.pubkey(), 100_000_000_000).unwrap();
        let user_x = Pubkey::new_unique();
        let user_y = Pubkey::new_unique();
        let decimals_x = mint_decimals(&svm.get_account(&mint_x).unwrap());
        let decimals_y = mint_decimals(&svm.get_account(&mint_y).unwrap());
        let native_x = mint_x == pk(NATIVE_MINT);
        let native_y = mint_y == pk(NATIVE_MINT);
        let rent = svm.minimum_balance_for_rent_exemption(TOKEN_ACCOUNT_LEN);
        for (key, mint, amount, native) in [
            (user_x, mint_x, 10u64.pow(decimals_x as u32) * 10_000, native_x),
            (user_y, mint_y, 10u64.pow(decimals_y as u32) * 10_000, native_y),
        ] {
            let data = token_account_data(&mint, &user.pubkey(), amount, if native { Some(rent) } else { None });
            let lamports = rent + if native { amount } else { 0 };
            svm.set_account(key, Account { lamports, data, owner: pk(TOKEN), executable: false, rent_epoch: 0 }).unwrap();
        }

        let mut clock = svm.get_sysvar::<Clock>();
        clock.unix_timestamp = timestamp;
        svm.set_sysvar(&clock);

        Harness { svm, snapshot, pool, mint_x, mint_y, reserve_x, reserve_y, oracle, active_id, timestamp, indices, arrays, user, user_x, user_y }
    }

    fn array_for(&self, bin_id: i32) -> Pubkey {
        let index = i64::from(bin_id).div_euclid(70);
        let position = self.indices.iter().position(|&i| i == index).expect("array absente du snapshot");
        self.arrays[position]
    }

    fn swap(&mut self, swap_for_y: bool, amount_in: u64, now: i64) -> Value {
        let pre = self.state();
        let (user_in, user_out) = if swap_for_y { (self.user_x, self.user_y) } else { (self.user_y, self.user_x) };
        let in_before = token_amount(&self.svm.get_account(&user_in).unwrap());
        let out_before = token_amount(&self.svm.get_account(&user_out).unwrap());
        let active_array = i64::from(self.active_id).div_euclid(70);
        let position = self.indices.iter().position(|&i| i == active_array).unwrap();
        let mut remaining = Vec::new();
        if swap_for_y {
            for k in (0..=position).rev() {
                remaining.push(AccountMeta::new(self.arrays[k], false));
            }
        } else {
            for k in position..self.arrays.len() {
                remaining.push(AccountMeta::new(self.arrays[k], false));
            }
        }
        let mut metas = vec![
            AccountMeta::new(self.pool, false),
            AccountMeta::new_readonly(pk(DLMM), false),
            AccountMeta::new(self.reserve_x, false),
            AccountMeta::new(self.reserve_y, false),
            AccountMeta::new(user_in, false),
            AccountMeta::new(user_out, false),
            AccountMeta::new_readonly(self.mint_x, false),
            AccountMeta::new_readonly(self.mint_y, false),
            AccountMeta::new(self.oracle, false),
            AccountMeta::new_readonly(pk(DLMM), false),
            AccountMeta::new(self.user.pubkey(), true),
            AccountMeta::new_readonly(pk(TOKEN), false),
            AccountMeta::new_readonly(pk(TOKEN), false),
            AccountMeta::new_readonly(pk(MEMO), false),
            AccountMeta::new_readonly(event_authority(), false),
            AccountMeta::new_readonly(pk(DLMM), false),
        ];
        metas.extend(remaining);
        let mut data = discriminator("swap2");
        data.extend_from_slice(&amount_in.to_le_bytes());
        data.extend_from_slice(&0u64.to_le_bytes());
        data.extend_from_slice(&0u32.to_le_bytes());
        let _ = self.send(Instruction { program_id: pk(DLMM), accounts: metas, data }, &[], now);
        let in_after = token_amount(&self.svm.get_account(&user_in).unwrap());
        let out_after = token_amount(&self.svm.get_account(&user_out).unwrap());
        json!({
            "timestamp": now,
            "pre": pre,
            "post": self.state(),
            "swap_for_y": swap_for_y,
            "amount_in_requested": amount_in.to_string(),
            "amount_in_consumed": (in_before - in_after).to_string(),
            "amount_out": (out_after - out_before).to_string(),
        })
    }

    fn send(&mut self, ix: Instruction, extra_signers: &[&Keypair], now: i64) -> u64 {
        let mut clock = self.svm.get_sysvar::<Clock>();
        clock.unix_timestamp = now;
        self.svm.set_sysvar(&clock);
        let blockhash = self.svm.latest_blockhash();
        let mut signers: Vec<&Keypair> = vec![&self.user];
        signers.extend_from_slice(extra_signers);
        let limit = ComputeBudgetInstruction::set_compute_unit_limit(1_400_000);
        let tx = Transaction::new_signed_with_payer(&[limit, ix], Some(&self.user.pubkey()), &signers, blockhash);
        match self.svm.send_transaction(VersionedTransaction::from(tx)) {
            Ok(meta) => meta.compute_units_consumed,
            Err(error) => panic!("transaction echouee: {:?}\n{}", error.err, error.meta.pretty_logs()),
        }
    }

    fn state(&self) -> Value {
        let clock = self.svm.get_sysvar::<Clock>();
        let mut arrays = serde_json::Map::new();
        for key in &self.arrays {
            arrays.insert(key.to_string(), Value::String(B64.encode(&self.svm.get_account(key).unwrap().data)));
        }
        json!({
            "timestamp": clock.unix_timestamp,
            "slot": clock.slot,
            "lb_pair": B64.encode(&self.svm.get_account(&self.pool).unwrap().data),
            "bin_arrays": arrays,
        })
    }

    fn user_balances(&self) -> Value {
        json!({
            "x": token_amount(&self.svm.get_account(&self.user_x).unwrap()).to_string(),
            "y": token_amount(&self.svm.get_account(&self.user_y).unwrap()).to_string(),
        })
    }
}

fn main() {
    let mode = std::env::args().nth(1).unwrap_or_else(|| "swaps".to_string());
    let snapshot_dir = std::env::args().nth(2).unwrap_or_else(|| "runs/snapshot_solusdc_nolo".to_string());
    let out_path = std::env::args().nth(3).unwrap_or_else(|| format!("runs/simcheck/{mode}.json"));
    let mut harness = Harness::load(&snapshot_dir);
    let records = if mode == "positions" { run_positions(&mut harness) } else { run_swaps(&mut harness) };
    let path = std::path::Path::new(&out_path);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, serde_json::to_string_pretty(&records).unwrap()).unwrap();
    println!("ecrit {out_path}");
}

fn run_swaps(harness: &mut Harness) -> Value {
    let x_unit = 10u64.pow(mint_decimals(&harness.svm.get_account(&harness.mint_x).unwrap()) as u32);
    let y_unit = 10u64.pow(mint_decimals(&harness.svm.get_account(&harness.mint_y).unwrap()) as u32);
    let swaps: Vec<(bool, u64)> = vec![
        (false, y_unit / 10), (true, x_unit / 10), (false, y_unit / 2), (true, x_unit / 2),
        (false, y_unit * 5), (true, x_unit * 2), (false, y_unit * 20), (true, x_unit * 5),
        (false, y_unit / 4), (true, x_unit / 4), (false, y_unit), (true, x_unit),
    ];
    let mut records = Vec::new();
    for (index, (swap_for_y, amount_in)) in swaps.iter().enumerate() {
        let record = harness.swap(*swap_for_y, *amount_in, harness.timestamp + 60 * index as i64);
        println!("swap {index} sens_y={swap_for_y} demande={amount_in} consomme={} sorti={}", record["amount_in_consumed"], record["amount_out"]);
        records.push(record);
    }
    Value::Array(records)
}

fn run_positions(harness: &mut Harness) -> Value {
    let active = harness.active_id;
    let lower = active - 20;
    let width = 41;
    let upper = lower + width - 1;
    let position = Keypair::new();
    let now = harness.timestamp;
    let pre_add = harness.state();
    let balances_before = harness.user_balances();

    // Mesure du cout d'initialisation d'un BinArray (CU + loyer reel).
    let new_index: i64 = -377;
    let (new_array, _) = Pubkey::find_program_address(
        &[b"bin_array", harness.pool.as_ref(), &new_index.to_le_bytes()],
        &pk(DLMM),
    );
    let mut data = discriminator("initialize_bin_array");
    data.extend_from_slice(&new_index.to_le_bytes());
    let init_array = Instruction {
        program_id: pk(DLMM),
        accounts: vec![
            AccountMeta::new(harness.pool, false),
            AccountMeta::new(new_array, false),
            AccountMeta::new(harness.user.pubkey(), true),
            AccountMeta::new_readonly(pk(SYSTEM), false),
        ],
        data,
    };
    let sol_before = harness.svm.get_balance(&harness.user.pubkey()).unwrap();
    let cu_array = harness.send(init_array, &[], now);
    let sol_after = harness.svm.get_balance(&harness.user.pubkey()).unwrap();
    println!("CU initialize_bin_array: {cu_array} | lamports debites {}", sol_before - sol_after);

    // initialize_position
    let mut data = discriminator("initialize_position");
    data.extend_from_slice(&lower.to_le_bytes());
    data.extend_from_slice(&width.to_le_bytes());
    let init = Instruction {
        program_id: pk(DLMM),
        accounts: vec![
            AccountMeta::new(harness.user.pubkey(), true),
            AccountMeta::new(position.pubkey(), true),
            AccountMeta::new_readonly(harness.pool, false),
            AccountMeta::new_readonly(harness.user.pubkey(), true),
            AccountMeta::new_readonly(pk(SYSTEM), false),
            AccountMeta::new_readonly(solana_sdk::sysvar::rent::id(), false),
            AccountMeta::new_readonly(event_authority(), false),
            AccountMeta::new_readonly(pk(DLMM), false),
        ],
        data,
    };
    let cu_init = harness.send(init, &[&position], now);
    println!("CU initialize_position: {cu_init}");

    // add_liquidity_by_strategy (SpotBalanced = 3)
    let amount_x = 2_000_000_000u64;
    let amount_y = 100_000_000u64;
    let lower_array = harness.array_for(lower);
    let upper_array = harness.array_for(upper);
    let mut data = discriminator("add_liquidity_by_strategy");
    data.extend_from_slice(&amount_x.to_le_bytes());
    data.extend_from_slice(&amount_y.to_le_bytes());
    data.extend_from_slice(&active.to_le_bytes());
    data.extend_from_slice(&10i32.to_le_bytes());
    data.extend_from_slice(&lower.to_le_bytes());
    data.extend_from_slice(&upper.to_le_bytes());
    data.push(3u8); // StrategyType::SpotBalanced
    data.extend_from_slice(&[0u8; 64]);
    let add = Instruction {
        program_id: pk(DLMM),
        accounts: vec![
            AccountMeta::new(position.pubkey(), false),
            AccountMeta::new(harness.pool, false),
            AccountMeta::new_readonly(pk(DLMM), false),
            AccountMeta::new(harness.user_x, false),
            AccountMeta::new(harness.user_y, false),
            AccountMeta::new(harness.reserve_x, false),
            AccountMeta::new(harness.reserve_y, false),
            AccountMeta::new_readonly(harness.mint_x, false),
            AccountMeta::new_readonly(harness.mint_y, false),
            AccountMeta::new(lower_array, false),
            AccountMeta::new(upper_array, false),
            AccountMeta::new(harness.user.pubkey(), true),
            AccountMeta::new_readonly(pk(TOKEN), false),
            AccountMeta::new_readonly(pk(TOKEN), false),
            AccountMeta::new_readonly(event_authority(), false),
            AccountMeta::new_readonly(pk(DLMM), false),
        ],
        data,
    };
    let cu_add = harness.send(add, &[], now + 1);
    println!("CU add_liquidity_by_strategy: {cu_add}");
    let add_record = json!({
        "stage": "add",
        "timestamp": now + 1,
        "lower_bin_id": lower,
        "width": width,
        "amount_x": amount_x.to_string(),
        "amount_y": amount_y.to_string(),
        "pre": pre_add,
        "post": harness.state(),
        "position": B64.encode(&harness.svm.get_account(&position.pubkey()).unwrap().data),
        "user_before": balances_before,
        "user_after": harness.user_balances(),
    });
    println!("depot: {}", add_record);

    // swaps sur la position
    let x_unit = 10u64.pow(mint_decimals(&harness.svm.get_account(&harness.mint_x).unwrap()) as u32);
    let y_unit = 10u64.pow(mint_decimals(&harness.svm.get_account(&harness.mint_y).unwrap()) as u32);
    let mut records = vec![add_record];
    for (index, (swap_for_y, amount_in)) in [(false, y_unit / 5), (true, x_unit / 2), (false, y_unit)].iter().enumerate() {
        let record = harness.swap(*swap_for_y, *amount_in, now + 10 + 60 * index as i64);
        println!("swap {index} consomme={} sorti={}", record["amount_in_consumed"], record["amount_out"]);
        records.push(record);
    }

    // claim_fee
    let pre_claim = harness.state();
    let balances_before = harness.user_balances();
    let claim = Instruction {
        program_id: pk(DLMM),
        accounts: vec![
            AccountMeta::new(harness.pool, false),
            AccountMeta::new(position.pubkey(), false),
            AccountMeta::new(lower_array, false),
            AccountMeta::new(upper_array, false),
            AccountMeta::new(harness.user.pubkey(), true),
            AccountMeta::new(harness.reserve_x, false),
            AccountMeta::new(harness.reserve_y, false),
            AccountMeta::new(harness.user_x, false),
            AccountMeta::new(harness.user_y, false),
            AccountMeta::new_readonly(harness.mint_x, false),
            AccountMeta::new_readonly(harness.mint_y, false),
            AccountMeta::new_readonly(pk(TOKEN), false),
            AccountMeta::new_readonly(event_authority(), false),
            AccountMeta::new_readonly(pk(DLMM), false),
        ],
        data: discriminator("claim_fee"),
    };
    let cu_claim = harness.send(claim, &[], now + 200);
    println!("CU claim_fee: {cu_claim}");
    records.push(json!({
        "stage": "claim",
        "timestamp": now + 200,
        "pre": pre_claim,
        "post": harness.state(),
        "position": B64.encode(&harness.svm.get_account(&position.pubkey()).unwrap().data),
        "user_before": balances_before,
        "user_after": harness.user_balances(),
    }));

    // remove_liquidity sur toute la range
    let pre_remove = harness.state();
    let balances_before = harness.user_balances();
    let mut data = discriminator("remove_liquidity");
    data.extend_from_slice(&(width as u32).to_le_bytes());
    for bin_id in lower..=upper {
        data.extend_from_slice(&bin_id.to_le_bytes());
        data.extend_from_slice(&10_000u16.to_le_bytes());
    }
    let remove = Instruction {
        program_id: pk(DLMM),
        accounts: vec![
            AccountMeta::new(position.pubkey(), false),
            AccountMeta::new(harness.pool, false),
            AccountMeta::new_readonly(pk(DLMM), false),
            AccountMeta::new(harness.user_x, false),
            AccountMeta::new(harness.user_y, false),
            AccountMeta::new(harness.reserve_x, false),
            AccountMeta::new(harness.reserve_y, false),
            AccountMeta::new_readonly(harness.mint_x, false),
            AccountMeta::new_readonly(harness.mint_y, false),
            AccountMeta::new(lower_array, false),
            AccountMeta::new(upper_array, false),
            AccountMeta::new(harness.user.pubkey(), true),
            AccountMeta::new_readonly(pk(TOKEN), false),
            AccountMeta::new_readonly(pk(TOKEN), false),
            AccountMeta::new_readonly(event_authority(), false),
            AccountMeta::new_readonly(pk(DLMM), false),
        ],
        data,
    };
    let cu_remove = harness.send(remove, &[], now + 260);
    println!("CU remove_liquidity: {cu_remove}");
    records.push(json!({
        "stage": "remove",
        "timestamp": now + 260,
        "pre": pre_remove,
        "post": harness.state(),
        "position": B64.encode(&harness.svm.get_account(&position.pubkey()).unwrap().data),
        "user_before": balances_before,
        "user_after": harness.user_balances(),
    }));

    // close_position : CU et remboursement du loyer
    let sol_before = harness.svm.get_balance(&harness.user.pubkey()).unwrap();
    let close = Instruction {
        program_id: pk(DLMM),
        accounts: vec![
            AccountMeta::new(position.pubkey(), false),
            AccountMeta::new(harness.pool, false),
            AccountMeta::new(lower_array, false),
            AccountMeta::new(upper_array, false),
            AccountMeta::new(harness.user.pubkey(), true),
            AccountMeta::new(harness.user.pubkey(), false),
            AccountMeta::new_readonly(event_authority(), false),
            AccountMeta::new_readonly(pk(DLMM), false),
        ],
        data: discriminator("close_position"),
    };
    let cu_close = harness.send(close, &[], now + 300);
    let sol_after = harness.svm.get_balance(&harness.user.pubkey()).unwrap();
    println!("CU close_position: {cu_close} | lamports rendus {}", sol_after - sol_before);

    Value::Array(records)
}
