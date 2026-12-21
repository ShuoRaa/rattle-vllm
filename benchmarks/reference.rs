// SPDX-License-Identifier: Apache-2.0
//! Independent, dense-cache Stories260K reference. Input and output are token IDs.
use std::io::{self, BufRead};
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
fn rms(x: &[f32], w: &[f32]) -> Vec<f32> {
    let r = 1.0 / (dot(x, x) / 64.0 + 1e-5).sqrt();
    x.iter().zip(w).map(|(&a, &b)| a * r * b).collect()
}
fn mul(w: &[f32], x: &[f32]) -> Vec<f32> {
    w.chunks_exact(x.len()).map(|r| dot(r, x)).collect()
}
fn rotate(x: &mut [f32], pos: usize) {
    for head in x.chunks_exact_mut(8) {
        for (i, p) in head.chunks_exact_mut(2).enumerate() {
            let (s, c) = (pos as f64 / 10000f64.powf(i as f64 / 4.0)).sin_cos();
            let (s, c) = (s as f32, c as f32);
            (p[0], p[1]) = (c * p[0] - s * p[1], s * p[0] + c * p[1]);
        }
    }
}
fn attention(q: &[f32], kv: &[(Vec<f32>, Vec<f32>)]) -> Vec<f32> {
    let mut y = Vec::new();
    for (h, query) in q.chunks_exact(8).enumerate() {
        let start = h / 2 * 8;
        let scores: Vec<_> = kv
            .iter()
            .map(|(k, _)| dot(query, &k[start..start + 8]) / 8f32.sqrt())
            .collect();
        let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.;
        let mut out = [0.; 8];
        for (score, (_, v)) in scores.into_iter().zip(kv) {
            let p = ((score - max) as f64).exp() as f32;
            sum += p;
            for i in 0..8 {
                out[i] += p * v[start + i];
            }
        }
        y.extend(out.map(|v| v / sum));
    }
    y
}
fn main() {
    let bytes = std::fs::read("stories260K.bin").unwrap();
    assert_eq!(bytes.len(), 1056540);
    let weights: Vec<f32> = bytes[28..]
        .chunks_exact(4)
        .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
        .collect();
    let mut rest = &weights[..];
    let mut take = |n| {
        let (a, b) = rest.split_at(n);
        rest = b;
        a
    };
    let embed = take(512 * 64);
    let blocks: Vec<_> = [64, 4096, 2048, 2048, 4096, 64, 172 * 64, 172 * 64, 172 * 64]
        .into_iter()
        .map(|width| take(width * 5).chunks_exact(width).collect::<Vec<_>>())
        .collect();
    let final_norm = take(64);
    for line in io::stdin().lock().lines() {
        let mut args: Vec<usize> = line
            .unwrap()
            .split_whitespace()
            .map(|s| s.parse().unwrap())
            .collect();
        let count = args.remove(0);
        let prompt = args.len();
        assert!(count > 0 && prompt > 0 && prompt + count - 1 <= 512);
        let mut history = vec![Vec::new(); 5];
        for pos in 0..prompt + count - 1 {
            let mut x = embed[args[pos] * 64..][..64].to_vec();
            for l in 0..5 {
                let w = |i: usize| blocks[i][l];
                let a = rms(&x, w(0));
                let mut q = mul(w(1), &a);
                let mut k = mul(w(2), &a);
                rotate(&mut q, pos);
                rotate(&mut k, pos);
                history[l].push((k, mul(w(3), &a)));
                let y = mul(w(4), &attention(&q, &history[l]));
                for i in 0..64 {
                    x[i] += y[i];
                }
                let b = rms(&x, w(5));
                let mut u = mul(w(6), &b);
                for (a, g) in u.iter_mut().zip(mul(w(8), &b)) {
                    *a = *a / (1. + (-(*a as f64)).exp() as f32) * g;
                }
                let y = mul(w(7), &u);
                for i in 0..64 {
                    x[i] += y[i];
                }
            }
            if pos + 1 >= prompt {
                let logits = mul(embed, &rms(&x, final_norm));
                let best = (1..512).fold(0, |a, b| if logits[b] > logits[a] { b } else { a });
                if best == 1 || best == 2 {
                    break;
                }
                args.push(best);
            }
        }
        println!(
            "{}",
            args[prompt..]
                .iter()
                .map(|v| v.to_string())
                .collect::<Vec<_>>()
                .join(" ")
        );
    }
}
