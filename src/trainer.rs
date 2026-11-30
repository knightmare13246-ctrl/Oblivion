use crate::eval::nnue::NnueNetwork;
use rayon::prelude::*;
use std::fs::File;
use std::hash::{Hash, Hasher};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::thread;
use std::time::Instant;

use crate::nnue_format::{
    NNUE_FEATURES, NNUE_HIDDEN, NNUE_QA, NNUE_QB, NNUE_SCALE, ONUE_MAGIC, ObinRecord,
};

#[inline(always)]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn read_records(path: &str, gm: bool, hash: &mut impl Hasher) -> Vec<ObinRecord> {
    let raw = std::fs::read(path).expect("read dataset");
    let payload = if gm {
        raw.strip_prefix(b"OGM00001")
            .expect("invalid GM dataset header")
    } else {
        &raw
    };
    assert!(
        !payload.is_empty() && payload.len() % 32 == 0,
        "invalid dataset length"
    );
    raw.hash(hash);
    payload
        .chunks_exact(32)
        .map(|chunk| {
            let mut rec = ObinRecord::from_bytes(chunk.try_into().unwrap());
            if !gm {
                rec.pad = 0;
            }
            assert!(rec.stm <= 1 && rec.wdl <= 2 && (!gm || (1..=1001).contains(&rec.pad)));
            rec
        })
        .collect()
}

fn teacher_target(rec: &ObinRecord) -> f32 {
    if rec.pad == 0 {
        sigmoid(rec.eval as f32 / NNUE_SCALE as f32)
    } else {
        (rec.pad - 1) as f32 / 1000.0
    }
}

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn uniform(&mut self, lo: f32, hi: f32) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32);
        lo + u * (hi - lo)
    }
}

struct SparseGrad {
    ft_w: Vec<f32>,
    ft_b: Vec<f32>,
    out_w: Vec<f32>,
    out_b: f32,
    loss_sum: f64,
}

impl SparseGrad {
    fn new() -> Self {
        SparseGrad {
            ft_w: vec![0.0; NNUE_FEATURES * NNUE_HIDDEN],
            ft_b: vec![0.0; NNUE_HIDDEN],
            out_w: vec![0.0; NNUE_HIDDEN * 2],
            out_b: 0.0,
            loss_sum: 0.0,
        }
    }

    fn zero(&mut self) {
        self.ft_w.fill(0.0);
        self.ft_b.fill(0.0);
        self.out_w.fill(0.0);
        self.out_b = 0.0;
        self.loss_sum = 0.0;
    }
}

const CKPT_MAGIC: &[u8; 8] = b"OCKP0001";

fn write_f32_slice(bw: &mut BufWriter<File>, s: &[f32]) {
    for &v in s {
        bw.write_all(&v.to_le_bytes()).unwrap();
    }
}

fn read_f32_slice(br: &mut BufReader<File>, s: &mut [f32]) -> Result<(), String> {
    let mut buf = [0u8; 4];
    for v in s.iter_mut() {
        br.read_exact(&mut buf).map_err(|e| e.to_string())?;
        *v = f32::from_le_bytes(buf);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn save_checkpoint(
    ckpt_path: &str,
    epoch: usize,
    fingerprint: Option<u64>,
    stale_epochs: usize,
    step: usize,
    rng_state: u64,
    best_val_loss: f64,
    ft_w: &[f32],
    ft_b: &[f32],
    out_w: &[f32],
    out_b: f32,
    m_ft_w: &[f32],
    v_ft_w: &[f32],
    m_ft_b: &[f32],
    v_ft_b: &[f32],
    m_out_w: &[f32],
    v_out_w: &[f32],
    m_out_b: f32,
    v_out_b: f32,
    best_ft_w: &[f32],
    best_ft_b: &[f32],
    best_out_w: &[f32],
    best_out_b: f32,
) {
    let tmp_path = format!("{ckpt_path}.tmp");
    let f = File::create(&tmp_path).expect("create .ckpt.tmp");
    let mut bw = BufWriter::new(f);
    bw.write_all(if fingerprint.is_some() {
        b"OCKP0002"
    } else {
        CKPT_MAGIC
    })
    .unwrap();
    if let Some(id) = fingerprint {
        bw.write_all(&id.to_le_bytes()).unwrap();
        bw.write_all(&(stale_epochs as u64).to_le_bytes()).unwrap();
    }
    bw.write_all(&(epoch as u64).to_le_bytes()).unwrap();
    bw.write_all(&(step as u64).to_le_bytes()).unwrap();
    bw.write_all(&rng_state.to_le_bytes()).unwrap();
    bw.write_all(&best_val_loss.to_le_bytes()).unwrap();
    bw.write_all(&out_b.to_le_bytes()).unwrap();
    bw.write_all(&m_out_b.to_le_bytes()).unwrap();
    bw.write_all(&v_out_b.to_le_bytes()).unwrap();
    bw.write_all(&best_out_b.to_le_bytes()).unwrap();
    for s in [
        ft_w, ft_b, out_w, m_ft_w, v_ft_w, m_ft_b, v_ft_b, m_out_w, v_out_w, best_ft_w, best_ft_b,
        best_out_w,
    ] {
        write_f32_slice(&mut bw, s);
    }
    bw.flush().unwrap();
    bw.get_ref().sync_all().unwrap();
    drop(bw);
    std::fs::rename(&tmp_path, ckpt_path).expect("rename .ckpt.tmp -> .ckpt");
}

pub fn run_train(args: &[String]) {
    let mut data_path = String::new();
    let mut out_path = String::from("oblivion.onue");
    let mut val_path = None;
    let mut test_path = None;
    let mut seed = 42u64;
    let mut epochs: usize = 10;
    let mut batch_size: usize = 4096;
    let mut lr: f32 = 0.001;
    let mut lambda: f32 = 0.7;
    let mut resume = false;
    let mut threads: usize = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--val" if i + 1 < args.len() => {
                val_path = Some(args[i + 1].clone());
                i += 2;
            }
            "--test" if i + 1 < args.len() => {
                test_path = Some(args[i + 1].clone());
                i += 2;
            }
            "--seed" if i + 1 < args.len() => {
                seed = args[i + 1].parse().expect("invalid seed");
                i += 2;
            }
            "--data" if i + 1 < args.len() => {
                data_path = args[i + 1].clone();
                i += 2;
            }
            "--out" if i + 1 < args.len() => {
                out_path = args[i + 1].clone();
                i += 2;
            }
            "--epochs" if i + 1 < args.len() => {
                epochs = args[i + 1].parse().unwrap_or(10);
                i += 2;
            }
            "--batch" if i + 1 < args.len() => {
                batch_size = args[i + 1].parse().unwrap_or(4096);
                i += 2;
            }
            "--lr" if i + 1 < args.len() => {
                lr = args[i + 1].parse().unwrap_or(0.001);
                i += 2;
            }
            "--lambda" if i + 1 < args.len() => {
                lambda = args[i + 1].parse().unwrap_or(0.7);
                i += 2;
            }
            "--resume" => {
                resume = true;
                i += 1;
            }
            "--threads" if i + 1 < args.len() => {
                threads = args[i + 1].parse().unwrap_or(4).max(1);
                i += 2;
            }
            _ => i += 1,
        }
    }

    if data_path.is_empty() {
        eprintln!(
            "Usage: oblivion train --data <data.obin> --out <net.onue> [--epochs 10] [--batch 4096] [--lr 0.001] [--lambda 0.7] [--resume] [--threads N] [--val <gm-val.obin>] [--seed N]"
        );
        return;
    }

    assert!(
        batch_size > 0 && epochs > 0 && lr.is_finite() && lr > 0.0 && (0.0..=1.0).contains(&lambda)
    );
    let gm = val_path.is_some();
    assert!(gm || test_path.is_none(), "--test requires --val");
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap();
    let mut hash = std::collections::hash_map::DefaultHasher::new();
    (
        seed,
        epochs,
        batch_size,
        threads,
        lr.to_bits(),
        lambda.to_bits(),
    )
        .hash(&mut hash);
    let mut records = read_records(&data_path, gm, &mut hash);
    let mut rng = Rng(seed);
    let val_records = if let Some(path) = val_path {
        read_records(&path, true, &mut hash)
    } else {
        for idx in (1..records.len()).rev() {
            let j = (rng.next_u64() as usize) % (idx + 1);
            records.swap(idx, j);
        }
        let count = if records.len() >= 40 {
            records.len() / 20
        } else {
            0
        };
        records.split_off(records.len() - count)
    };
    let fingerprint = gm.then(|| hash.finish());
    let train_recs = &records;
    let val_recs = &val_records;
    let train_count = train_recs.len();
    let val_count = val_recs.len();

    let mut ft_w = vec![0.0f32; NNUE_FEATURES * NNUE_HIDDEN];
    let mut ft_b = vec![0.0f32; NNUE_HIDDEN];
    let mut out_w = vec![0.0f32; NNUE_HIDDEN * 2];
    let mut out_b = 0.0f32;

    for x in &mut ft_w {
        *x = rng.uniform(-0.05, 0.05);
    }
    for x in &mut out_w {
        *x = rng.uniform(-0.05, 0.05);
    }

    // AdamW moments
    let mut m_ft_w = vec![0.0f32; ft_w.len()];
    let mut v_ft_w = vec![0.0f32; ft_w.len()];
    let mut m_ft_b = vec![0.0f32; ft_b.len()];
    let mut v_ft_b = vec![0.0f32; ft_b.len()];
    let mut m_out_w = vec![0.0f32; out_w.len()];
    let mut v_out_w = vec![0.0f32; out_w.len()];
    let mut m_out_b = 0.0f32;
    let mut v_out_b = 0.0f32;

    let mut indices: Vec<usize> = (0..train_count).collect();
    let mut step = 0usize;
    let total_steps = epochs * ((train_count + batch_size - 1) / batch_size).max(1);
    let mut best_val_loss = f64::INFINITY;
    let mut best_ft_w = ft_w.clone();
    let mut best_ft_b = ft_b.clone();
    let mut best_out_w = out_w.clone();
    let mut best_out_b = out_b;
    let mut start_epoch = 1usize;
    let mut stale_epochs = 0;

    let ckpt_path = format!("{out_path}.ckpt");
    if resume && Path::new(&ckpt_path).exists() {
        if let Ok(f) = File::open(&ckpt_path) {
            let mut br = BufReader::new(f);
            let mut magic = [0u8; 8];
            if br.read_exact(&mut magic).is_ok()
                && &magic == if gm { b"OCKP0002" } else { CKPT_MAGIC }
            {
                let mut u8_64 = [0u8; 8];
                let mut u8_32 = [0u8; 4];
                let mut ok = true;
                let mut read_u64 = |br: &mut BufReader<File>| -> usize {
                    if br.read_exact(&mut u8_64).is_err() {
                        ok = false;
                        0
                    } else {
                        u64::from_le_bytes(u8_64) as usize
                    }
                };
                if let Some(id) = fingerprint {
                    assert_eq!(
                        id,
                        read_u64(&mut br) as u64,
                        "checkpoint dataset/config changed"
                    );
                    stale_epochs = read_u64(&mut br);
                }
                let saved_epoch = read_u64(&mut br);
                step = read_u64(&mut br);
                if br.read_exact(&mut u8_64).is_ok() {
                    rng.0 = u64::from_le_bytes(u8_64);
                } else {
                    ok = false;
                }
                if br.read_exact(&mut u8_64).is_ok() {
                    best_val_loss = f64::from_le_bytes(u8_64);
                } else {
                    ok = false;
                }
                if br.read_exact(&mut u8_32).is_ok() {
                    out_b = f32::from_le_bytes(u8_32);
                } else {
                    ok = false;
                }
                if br.read_exact(&mut u8_32).is_ok() {
                    m_out_b = f32::from_le_bytes(u8_32);
                } else {
                    ok = false;
                }
                if br.read_exact(&mut u8_32).is_ok() {
                    v_out_b = f32::from_le_bytes(u8_32);
                } else {
                    ok = false;
                }
                if br.read_exact(&mut u8_32).is_ok() {
                    best_out_b = f32::from_le_bytes(u8_32);
                } else {
                    ok = false;
                }

                for s in [
                    &mut ft_w[..],
                    &mut ft_b[..],
                    &mut out_w[..],
                    &mut m_ft_w[..],
                    &mut v_ft_w[..],
                    &mut m_ft_b[..],
                    &mut v_ft_b[..],
                    &mut m_out_w[..],
                    &mut v_out_w[..],
                    &mut best_ft_w[..],
                    &mut best_ft_b[..],
                    &mut best_out_w[..],
                ] {
                    if read_f32_slice(&mut br, s).is_err() {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    start_epoch = saved_epoch + 1;
                    println!(
                        "Resumed from {ckpt_path} at epoch {saved_epoch} (best_val_loss={best_val_loss:.6})"
                    );
                }
            }
        }
    }

    assert!(
        !gm || !resume || !Path::new(&ckpt_path).exists() || start_epoch > 1,
        "invalid checkpoint"
    );
    if start_epoch > epochs || stale_epochs >= 3 {
        println!("Training already completed ({epochs}/{epochs} epochs).");
        export_onue(&out_path, &best_ft_w, &best_ft_b, &best_out_w, best_out_b);
        report_test(test_path.as_deref(), &out_path, &pool);
        return;
    }

    println!(
        "Training Oblivion NNUE (768 -> {NNUE_HIDDEN}x2 -> 1) on {train_count} train / {val_count} val positions ({threads} threads)..."
    );

    let mut worker_grads: Vec<SparseGrad> = (0..threads).map(|_| SparseGrad::new()).collect();
    let mut total_g = SparseGrad::new();

    for epoch in start_epoch..=epochs {
        let t0 = Instant::now();
        // Restart from canonical order each epoch so epoch-boundary resumes are reproducible.
        for (i, index) in indices.iter_mut().enumerate() {
            *index = i;
        }
        for idx in (1..indices.len()).rev() {
            let j = (rng.next_u64() as usize) % (idx + 1);
            indices.swap(idx, j);
        }

        let mut epoch_loss = 0.0f64;
        let mut batches = 0usize;

        for batch_idx in indices.chunks(batch_size) {
            step += 1;
            let cur_lr = lr
                * 0.5
                * (1.0 + (std::f32::consts::PI * (step as f32) / (total_steps as f32)).cos());
            let b_len = batch_idx.len();
            let chunk_size = (b_len + threads - 1) / threads;

            let ft_w_ref = &ft_w;
            let ft_b_ref = &ft_b;
            let out_w_ref = &out_w;
            pool.install(|| {
                worker_grads
                    .par_iter_mut()
                    .zip(batch_idx.par_chunks(chunk_size))
                    .for_each(|(g, sub)| {
                        g.zero();
                        let mut w_feats = [0u16; 32];
                        let mut b_feats = [0u16; 32];
                        let mut delta_stm = [0.0f32; NNUE_HIDDEN];
                        let mut delta_opp = [0.0f32; NNUE_HIDDEN];
                        let mut acc_stm = [0.0f32; NNUE_HIDDEN];
                        let mut acc_opp = [0.0f32; NNUE_HIDDEN];

                        for &rec_i in sub {
                            let rec = &train_recs[rec_i];
                            let n_feats = rec.extract_features(&mut w_feats, &mut b_feats);
                            let (stm_feats, opp_feats) = if rec.stm == 0 {
                                (&w_feats[..n_feats], &b_feats[..n_feats])
                            } else {
                                (&b_feats[..n_feats], &w_feats[..n_feats])
                            };

                            acc_stm.copy_from_slice(ft_b_ref);
                            acc_opp.copy_from_slice(ft_b_ref);
                            for &f in stm_feats {
                                let row = &ft_w_ref
                                    [(f as usize) * NNUE_HIDDEN..(f as usize + 1) * NNUE_HIDDEN];
                                for j in 0..NNUE_HIDDEN {
                                    acc_stm[j] += row[j];
                                }
                            }
                            for &f in opp_feats {
                                let row = &ft_w_ref
                                    [(f as usize) * NNUE_HIDDEN..(f as usize + 1) * NNUE_HIDDEN];
                                for j in 0..NNUE_HIDDEN {
                                    acc_opp[j] += row[j];
                                }
                            }

                            let mut raw_out = out_b;
                            for j in 0..NNUE_HIDDEN {
                                let a0 = acc_stm[j].clamp(0.0, 1.0);
                                let a1 = acc_opp[j].clamp(0.0, 1.0);
                                raw_out += (a0 * a0) * out_w_ref[j]
                                    + (a1 * a1) * out_w_ref[NNUE_HIDDEN + j];
                            }

                            let pred = sigmoid(raw_out);
                            let eval_target = teacher_target(rec);
                            let wdl_target = rec.wdl as f32 * 0.5;
                            let target = lambda * eval_target + (1.0 - lambda) * wdl_target;

                            let diff = pred - target;
                            g.loss_sum += (diff * diff) as f64;
                            let d_raw = 2.0 * diff * pred * (1.0 - pred) / (b_len as f32);

                            g.out_b += d_raw;
                            for j in 0..NNUE_HIDDEN {
                                let c0 = acc_stm[j].clamp(0.0, 1.0);
                                let c1 = acc_opp[j].clamp(0.0, 1.0);
                                g.out_w[j] += d_raw * (c0 * c0);
                                g.out_w[NNUE_HIDDEN + j] += d_raw * (c1 * c1);

                                let d_acc0 = if acc_stm[j] > 0.0 && acc_stm[j] < 1.0 {
                                    d_raw * out_w_ref[j] * 2.0 * acc_stm[j]
                                } else {
                                    0.0
                                };
                                let d_acc1 = if acc_opp[j] > 0.0 && acc_opp[j] < 1.0 {
                                    d_raw * out_w_ref[NNUE_HIDDEN + j] * 2.0 * acc_opp[j]
                                } else {
                                    0.0
                                };
                                g.ft_b[j] += d_acc0 + d_acc1;
                                delta_stm[j] = d_acc0;
                                delta_opp[j] = d_acc1;
                            }
                            for (features, delta) in
                                [(stm_feats, &delta_stm), (opp_feats, &delta_opp)]
                            {
                                for &feature in features {
                                    let start = feature as usize * NNUE_HIDDEN;
                                    for (grad, &value) in
                                        g.ft_w[start..start + NNUE_HIDDEN].iter_mut().zip(delta)
                                    {
                                        *grad += value;
                                    }
                                }
                            }
                        }
                    });
            });

            // Reduce gradients & parallel AdamW step
            total_g.zero();
            let active_workers = batch_idx.chunks(chunk_size.max(1)).len();
            for g in &worker_grads[..active_workers] {
                total_g.loss_sum += g.loss_sum;
                total_g.out_b += g.out_b;
                for j in 0..total_g.out_w.len() {
                    total_g.out_w[j] += g.out_w[j];
                }
                for j in 0..total_g.ft_b.len() {
                    total_g.ft_b[j] += g.ft_b[j];
                }
                for j in 0..total_g.ft_w.len() {
                    total_g.ft_w[j] += g.ft_w[j];
                }
            }

            epoch_loss += total_g.loss_sum / b_len as f64;
            batches += 1;

            let t_f = step as i32;
            let b1 = 0.9f32;
            let b2 = 0.999f32;
            let corr1 = 1.0 - b1.powi(t_f);
            let corr2 = 1.0 - b2.powi(t_f);
            let wd = 1e-4f32;

            let adam = |w: &mut [f32], m: &mut [f32], v: &mut [f32], grad: &[f32]| {
                for k in 0..w.len() {
                    let g = grad[k];
                    m[k] = b1 * m[k] + (1.0 - b1) * g;
                    v[k] = b2 * v[k] + (1.0 - b2) * g * g;
                    let m_hat = m[k] / corr1;
                    let v_hat = v[k] / corr2;
                    w[k] -= cur_lr * (m_hat / (v_hat.sqrt() + 1e-8) + wd * w[k]);
                }
            };

            let ft_chunk = (ft_w.len() + threads - 1) / threads;
            pool.install(|| {
                ft_w.par_chunks_mut(ft_chunk)
                    .zip(m_ft_w.par_chunks_mut(ft_chunk))
                    .zip(v_ft_w.par_chunks_mut(ft_chunk))
                    .zip(total_g.ft_w.par_chunks(ft_chunk))
                    .for_each(|(((weights, means), variances), grads)| {
                        adam(weights, means, variances, grads)
                    });
            });
            adam(&mut ft_b, &mut m_ft_b, &mut v_ft_b, &total_g.ft_b);
            adam(&mut out_w, &mut m_out_w, &mut v_out_w, &total_g.out_w);

            m_out_b = b1 * m_out_b + (1.0 - b1) * total_g.out_b;
            v_out_b = b2 * v_out_b + (1.0 - b2) * total_g.out_b * total_g.out_b;
            out_b -= cur_lr * ((m_out_b / corr1) / ((v_out_b / corr2).sqrt() + 1e-8));
        }

        let train_loss = epoch_loss / batches.max(1) as f64;
        let val_loss = if val_recs.is_empty() {
            train_loss
        } else if gm {
            let tmp_net = format!("{out_path}.validate");
            export_onue(&tmp_net, &ft_w, &ft_b, &out_w, out_b);
            let net = NnueNetwork::load(&tmp_net).unwrap();
            std::fs::remove_file(tmp_net).unwrap();
            pool.install(|| {
                val_recs
                    .par_iter()
                    .map(|rec| {
                        let target =
                            lambda * teacher_target(rec) + (1.0 - lambda) * rec.wdl as f32 * 0.5;
                        f64::from((integer_prediction(&net, rec) - target).powi(2))
                    })
                    .sum::<f64>()
            }) / val_count as f64
        } else {
            eval_loss(val_recs, &ft_w, &ft_b, &out_w, out_b, lambda, threads)
        };
        let improved = val_loss < best_val_loss;
        stale_epochs = if improved { 0 } else { stale_epochs + 1 };
        if improved {
            best_val_loss = val_loss;
            best_ft_w.copy_from_slice(&ft_w);
            best_ft_b.copy_from_slice(&ft_b);
            best_out_w.copy_from_slice(&out_w);
            best_out_b = out_b;
            export_onue(&out_path, &best_ft_w, &best_ft_b, &best_out_w, best_out_b);
        }
        save_checkpoint(
            &ckpt_path,
            epoch,
            fingerprint,
            stale_epochs,
            step,
            rng.0,
            best_val_loss,
            &ft_w,
            &ft_b,
            &out_w,
            out_b,
            &m_ft_w,
            &v_ft_w,
            &m_ft_b,
            &v_ft_b,
            &m_out_w,
            &v_out_w,
            m_out_b,
            v_out_b,
            &best_ft_w,
            &best_ft_b,
            &best_out_w,
            best_out_b,
        );
        let dt = t0.elapsed().as_secs_f64();
        println!(
            "Epoch {:2}/{} | train_loss={:.6} | val_loss={:.6}{} | {:.0} pos/s",
            epoch,
            epochs,
            train_loss,
            val_loss,
            if improved { " *" } else { "" },
            train_count as f64 / dt.max(1e-6)
        );
        if gm && stale_epochs >= 3 {
            break;
        }
    }

    export_onue(&out_path, &best_ft_w, &best_ft_b, &best_out_w, best_out_b);
    report_test(test_path.as_deref(), &out_path, &pool);
    println!("Exported best NNUE weights (val_loss={best_val_loss:.6}) to {out_path}");
}

fn integer_prediction(net: &NnueNetwork, rec: &ObinRecord) -> f32 {
    let mut white = [0; 32];
    let mut black = [0; 32];
    let n = rec.extract_features(&mut white, &mut black);
    let mut features = [&white[..n], &black[..n]];
    features.rotate_left(rec.stm as usize);
    let mut total = i64::from(net.out_bias);
    for (side, features) in features.into_iter().enumerate() {
        let mut accum = net.ft_bias;
        for &feature in features {
            let start = feature as usize * NNUE_HIDDEN;
            for (sum, &weight) in accum
                .iter_mut()
                .zip(&net.ft_weights[start..start + NNUE_HIDDEN])
            {
                *sum = sum.saturating_add(weight);
            }
        }
        for (i, &value) in accum.iter().enumerate() {
            total += i64::from(value.clamp(0, NNUE_QA)).pow(2)
                * i64::from(net.out_weights[side * NNUE_HIDDEN + i]);
        }
    }
    let cp = total * i64::from(NNUE_SCALE) / (i64::from(NNUE_QA).pow(2) * i64::from(NNUE_QB));
    sigmoid(cp as f32 / NNUE_SCALE as f32)
}

pub fn run_testnet(args: &[String]) {
    assert!(
        args.len() == 4 && args[0] == "--data" && args[2] == "--net",
        "Usage: oblivion testnet --data <test.obin> --net <candidate.onue>"
    );
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(8)
        .build()
        .unwrap();
    report_test(Some(&args[1]), &args[3], &pool);
}

fn report_test(path: Option<&str>, model: &str, pool: &rayon::ThreadPool) {
    let Some(path) = path else { return };
    let net = NnueNetwork::load(model).unwrap();
    let records = read_records(
        path,
        true,
        &mut std::collections::hash_map::DefaultHasher::new(),
    );
    let errors: Vec<_> = pool.install(|| {
        records
            .par_iter()
            .map(|rec| {
                let p = integer_prediction(&net, rec);
                (
                    rec.castling >> 4,
                    rec.stm,
                    f64::from((p - teacher_target(rec)).powi(2)),
                    f64::from((p - rec.wdl as f32 * 0.5).powi(2)),
                )
            })
            .collect()
    });
    for phase in 0..=3 {
        for stm in 0..=2 {
            if (phase == 3) != (stm == 2) {
                continue;
            }
            let (mut n, mut teacher, mut result) = (0, 0.0, 0.0);
            for &(p, s, t, r) in &errors {
                if phase == 3 || (p == phase && s == stm) {
                    n += 1;
                    teacher += t;
                    result += r;
                }
            }
            if n > 0 {
                println!(
                    "Locked test phase={phase} stm={stm} n={n} teacher_mse={:.6} result_mse={:.6}",
                    teacher / n as f64,
                    result / n as f64
                );
            }
        }
    }
}

fn eval_loss(
    recs: &[ObinRecord],
    ft_w: &[f32],
    ft_b: &[f32],
    out_w: &[f32],
    out_b: f32,
    lambda: f32,
    threads: usize,
) -> f64 {
    let chunk_size = (recs.len() + threads - 1) / threads.max(1);
    let loss_sum: f64 = thread::scope(|s| {
        let mut handles = Vec::new();
        for chunk in recs.chunks(chunk_size.max(1)) {
            handles.push(s.spawn(move || {
                let mut w_feats = [0u16; 32];
                let mut b_feats = [0u16; 32];
                let mut acc_stm = [0.0f32; NNUE_HIDDEN];
                let mut acc_opp = [0.0f32; NNUE_HIDDEN];
                let mut local_sum = 0.0f64;

                for rec in chunk {
                    let n_feats = rec.extract_features(&mut w_feats, &mut b_feats);
                    let (stm_feats, opp_feats) = if rec.stm == 0 {
                        (&w_feats[..n_feats], &b_feats[..n_feats])
                    } else {
                        (&b_feats[..n_feats], &w_feats[..n_feats])
                    };
                    acc_stm.copy_from_slice(ft_b);
                    acc_opp.copy_from_slice(ft_b);
                    for &f in stm_feats {
                        let row = &ft_w[(f as usize) * NNUE_HIDDEN..(f as usize + 1) * NNUE_HIDDEN];
                        for j in 0..NNUE_HIDDEN {
                            acc_stm[j] += row[j];
                        }
                    }
                    for &f in opp_feats {
                        let row = &ft_w[(f as usize) * NNUE_HIDDEN..(f as usize + 1) * NNUE_HIDDEN];
                        for j in 0..NNUE_HIDDEN {
                            acc_opp[j] += row[j];
                        }
                    }
                    let mut raw_out = out_b;
                    for j in 0..NNUE_HIDDEN {
                        let a0 = acc_stm[j].clamp(0.0, 1.0);
                        let a1 = acc_opp[j].clamp(0.0, 1.0);
                        raw_out += (a0 * a0) * out_w[j] + (a1 * a1) * out_w[NNUE_HIDDEN + j];
                    }
                    let pred = sigmoid(raw_out);
                    let eval_target = teacher_target(rec);
                    let wdl_target = rec.wdl as f32 * 0.5;
                    let target = lambda * eval_target + (1.0 - lambda) * wdl_target;
                    let diff = pred - target;
                    local_sum += (diff * diff) as f64;
                }
                local_sum
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).sum()
    });
    loss_sum / recs.len().max(1) as f64
}

fn export_onue(path: &str, ft_w: &[f32], ft_b: &[f32], out_w: &[f32], out_b: f32) {
    let tmp = format!("{path}.tmp");
    let f = File::create(&tmp).expect("create .onue file");
    let mut bw = BufWriter::new(f);
    bw.write_all(ONUE_MAGIC).unwrap();
    bw.write_all(&(NNUE_HIDDEN as u32).to_le_bytes()).unwrap();
    bw.write_all(&NNUE_QA.to_le_bytes()).unwrap();
    bw.write_all(&NNUE_QB.to_le_bytes()).unwrap();

    for &v in ft_w {
        let q = (v * NNUE_QA as f32).round().clamp(-32767.0, 32767.0) as i16;
        bw.write_all(&q.to_le_bytes()).unwrap();
    }
    for &v in ft_b {
        let q = (v * NNUE_QA as f32).round().clamp(-32767.0, 32767.0) as i16;
        bw.write_all(&q.to_le_bytes()).unwrap();
    }
    for &v in out_w {
        let q = (v * NNUE_QB as f32).round().clamp(-32767.0, 32767.0) as i16;
        bw.write_all(&q.to_le_bytes()).unwrap();
    }
    let scale_bias = (NNUE_QA as f64) * (NNUE_QA as f64) * (NNUE_QB as f64);
    let q_bias = (out_b as f64 * scale_bias).round() as i32;
    bw.write_all(&q_bias.to_le_bytes()).unwrap();
    bw.flush().unwrap();
    drop(bw);
    std::fs::rename(tmp, path).expect("publish ONUE");
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::Board;
    use crate::eval::{Evaluator, nnue::NnueEvaluator};
    use std::sync::Arc;

    #[test]
    fn packed_integer_inference_matches_engine_for_both_sides() {
        let net = Arc::new(NnueNetwork {
            ft_weights: (0..NNUE_FEATURES * NNUE_HIDDEN)
                .map(|i| ((i * 43 + i / 11) % 55) as i16 - 27)
                .collect(),
            ft_bias: [17; NNUE_HIDDEN],
            out_weights: std::array::from_fn(|i| (i % 17) as i16 - 7),
            out_bias: 313_000,
        });
        for (stm, expected) in [("w", 2), ("b", 0)] {
            let board = Board::from_fen(&format!(
                "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R {stm} KQkq - 2 3"
            ))
            .unwrap();
            let mut rec = ObinRecord::from_board(&board, 175, 2);
            assert_eq!(rec.wdl, expected);
            rec.pad = 876;
            assert_eq!(teacher_target(&rec), 0.875);
            let mut evaluator = NnueEvaluator::new(net.clone());
            let engine = sigmoid(evaluator.evaluate(&board) as f32 / NNUE_SCALE as f32);
            assert_eq!(integer_prediction(&net, &rec), engine);
        }
    }
}
