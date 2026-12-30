//! Qwen3-4B serves both as the prompt writer and the Klein text encoder.
//! The two passes share weights, but never share a conversation or KV cache.
use crate::weights::Weights;
use anyhow::{Context, Result, ensure};
use candle_core::{Device, Tensor};
use candle_nn::{ops, rotary_emb};
use rand::{Rng, SeedableRng, rngs::StdRng};
use std::path::Path;
use tokenizers::Tokenizer;

const HEAD: usize = 128;
const LIMIT: usize = 4096;
const PROMPT_TOKENS: usize = 192;
const CONTEXT: usize = 512;
const END: u32 = 151645;
const PAD: u32 = 151643; // <|endoftext|> in Qwen's text-only tokenizer
const ASSISTANT: &str = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
const INSTRUCTION: &str = include_str!("art-director.txt");

struct Cache {
    k: Tensor,
    v: Tensor,
}
pub struct Qwen {
    w: Weights,
    tok: Tokenizer,
}

fn encode(tok: &Tokenizer, text: &str) -> Result<Vec<u32>> {
    let ids = tok.encode(text, false).map_err(anyhow::Error::from_boxed)?;
    Ok(ids.get_ids().to_vec())
}

fn sample(logits: &[f32], rng: &mut StdRng) -> Result<u32> {
    ensure!(
        logits.iter().all(|v| v.is_finite()),
        "non-finite Qwen logits"
    );
    let mut best: Vec<_> = logits.iter().copied().enumerate().collect();
    best.select_nth_unstable_by(20, |a, b| b.1.total_cmp(&a.1));
    best.truncate(20);
    best.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    let max = best[0].1;
    let mut sum = 0.;
    for (_, score) in &mut best {
        sum += ((*score - max) / 0.75).exp();
        *score = sum;
    }
    let cutoff = best
        .iter()
        .find(|x| x.1 >= sum * 0.9)
        .context("empty distribution")?
        .1;
    let draw = rng.random::<f32>() * cutoff;
    Ok(best
        .iter()
        .find(|x| x.1 >= draw)
        .context("sampling failed")?
        .0 as u32)
}

impl Qwen {
    pub fn load(path: &Path) -> Result<Self> {
        let (w, tok) = Weights::load(path, "qwen3")?;
        let tok = tok.context("missing Qwen tokenizer")?;
        ensure!(
            encode(&tok, "<|im_start|>user\n")? == [151644, 872, 198],
            "incompatible Qwen chat tokens"
        );
        Ok(Self { w, tok })
    }

    pub fn write_prompt(&self, title: &str, body: &str, seed: u64) -> Result<String> {
        let escape = |s: &str| s.replace("<|", "< |");
        let mut prefix = format!(
            "<|im_start|>system\n{}<|im_end|>\n<|im_start|>user\nHeadline: {}",
            INSTRUCTION.trim(),
            escape(title)
        );
        if !body.is_empty() {
            prefix.push_str("\nArticle:\n");
        }
        let mut ids = encode(&self.tok, &prefix)?;
        let suffix = encode(&self.tok, ASSISTANT)?;
        ensure!(ids.len() + suffix.len() < LIMIT - 128, "headline too long");
        let budget = LIMIT - ids.len() - suffix.len();
        let article = encode(&self.tok, &escape(body))?;
        if article.len() <= budget {
            ids.extend(article);
        } else {
            eprintln!(
                "      Long post ({} tokens) · using the opening and ending",
                article.len()
            );
            let marker = encode(&self.tok, "\n[…]\n")?;
            let keep = budget - marker.len();
            let tail = keep / 4;
            ids.extend_from_slice(&article[..keep - tail]);
            ids.extend(marker);
            ids.extend_from_slice(&article[article.len() - tail..]);
        }
        ids.extend(suffix);
        eprintln!("      Reading {} tokens", ids.len());
        let mut cache: Vec<Option<Cache>> = (0..36).map(|_| None).collect();
        let mut rng = StdRng::seed_from_u64(seed);
        let mut generated = Vec::new();
        for i in 0..PROMPT_TOKENS {
            let h = self.forward(&ids, Some(&mut cache), ids.len())?;
            let last = self
                .w
                .norm("output_norm.weight", &h.narrow(0, h.dim(0)? - 1, 1)?)?;
            let logits = self
                .w
                .linear("token_embd", &last)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let next = sample(&logits, &mut rng)?;
            if matches!(next, PAD | END) {
                break;
            }
            generated.push(next);
            ids.clear();
            ids.push(next);
            if (i + 1) % 16 == 0 {
                eprintln!("      Composing · {} tokens", i + 1);
            }
        }
        let text = self
            .tok
            .decode(&generated, true)
            .map_err(anyhow::Error::from_boxed)?;
        let text = text
            .rsplit("</think>")
            .next()
            .unwrap_or_default()
            .trim()
            .trim_matches('"');
        ensure!(
            !text.is_empty() && !text.contains("<think>"),
            "Qwen returned no usable description"
        );
        Ok(text.to_owned())
    }

    pub fn condition(&self, text: &str) -> Result<Tensor> {
        let mut ids = encode(&self.tok, &format!("<|im_start|>user\n{text}{ASSISTANT}"))?;
        ensure!(
            ids.len() <= CONTEXT,
            "image description exceeds Klein's {CONTEXT}-token context"
        );
        let real = ids.len();
        ids.resize(CONTEXT, PAD);
        self.forward(&ids, None, real)
    }

    fn forward(
        &self,
        ids: &[u32],
        mut cache: Option<&mut [Option<Cache>]>,
        real: usize,
    ) -> Result<Tensor> {
        let writing = cache.is_some();
        let n = ids.len();
        let offset = match cache.as_deref().and_then(|c| c[0].as_ref()) {
            Some(c) => c.k.dim(1)?,
            None => 0,
        };
        let mut x = self.w.embedding(ids)?;
        let angles: Vec<_> = (offset..offset + n)
            .flat_map(|p| (0..HEAD / 2).map(move |j| p as f32 * 1e6f32.powf(-(j as f32) / 64.)))
            .collect();
        let angles = Tensor::from_vec(angles, (n, HEAD / 2), &Device::Cpu)?;
        let (cos, sin) = (angles.cos()?, angles.sin()?);
        let mask = if n > 1 {
            let values = (0..n)
                .flat_map(|t| {
                    (0..offset + n).map(move |s| {
                        if s <= t + offset && s < real + offset {
                            0.0f32
                        } else {
                            f32::NEG_INFINITY
                        }
                    })
                })
                .collect::<Vec<_>>();
            Some(Tensor::from_vec(values, (n, offset + n), &Device::Cpu)?)
        } else {
            None
        };
        let mut layers = Vec::with_capacity(3);
        for i in 0..if writing { 36 } else { 27 } {
            let name = format!("blk.{i}");
            let norm = |part: &str, h: &Tensor| self.w.norm(&format!("{name}.{part}.weight"), h);
            let proj = |part: &str, h: &Tensor| self.w.linear(&format!("{name}.{part}"), h);
            let a = norm("attn_norm", &x)?;
            let qk = |part: &str, heads: usize| -> Result<Tensor> {
                let h = proj(part, &a)?.reshape((n, heads, HEAD))?;
                let h = norm(&format!("{part}_norm"), &h)?
                    .transpose(0, 1)?
                    .contiguous()?;
                Ok(rotary_emb::rope(&h.unsqueeze(0)?, &cos, &sin)?.squeeze(0)?)
            };
            let q = qk("attn_q", 32)?;
            let mut k = qk("attn_k", 8)?;
            let mut v = proj("attn_v", &a)?
                .reshape((n, 8, HEAD))?
                .transpose(0, 1)?
                .contiguous()?;
            if let Some(c) = cache.as_deref_mut() {
                if let Some(old) = c[i].take() {
                    k = Tensor::cat(&[old.k, k], 1)?;
                    v = Tensor::cat(&[old.v, v], 1)?;
                }
                c[i] = Some(Cache {
                    k: k.clone(),
                    v: v.clone(),
                });
            }
            let attn = grouped_attention(&q, &k, &v, mask.as_ref())?;
            x = (x + proj("attn_output", &attn)?)?;
            let b = norm("ffn_norm", &x)?;
            let gated = (proj("ffn_gate", &b)?.silu()? * proj("ffn_up", &b)?)?;
            x = (x + proj("ffn_down", &gated)?)?;
            if !writing && [9, 18, 27].contains(&(i + 1)) {
                layers.push(x.clone());
            }
            if n > 1 && (i + 1) % 9 == 0 {
                eprintln!(
                    "      Qwen layer {}/{}",
                    i + 1,
                    if writing { 36 } else { 27 }
                );
            }
        }
        if writing {
            Ok(x)
        } else {
            Ok(Tensor::cat(&layers, 1)?)
        }
    }
}

// Four adjacent query heads share each key/value head. Chunk long inputs
// along the query axis so attention never needs a full 32 × 4096² matrix.
fn grouped_attention(q: &Tensor, k: &Tensor, v: &Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
    let n = q.dim(1)?;
    let total = k.dim(1)?;
    let chunk = (8_388_608 / (32 * total)).max(1);
    let mut parts = Vec::new();
    for start in (0..n).step_by(chunk) {
        let len = chunk.min(n - start);
        let q = q
            .narrow(1, start, len)?
            .contiguous()?
            .reshape((8, 4 * len, HEAD))?;
        let mut scores = q.matmul(&k.t()?)?.affine(1. / (HEAD as f64).sqrt(), 0.)?;
        if let Some(m) = mask {
            scores = scores
                .reshape((32, len, total))?
                .broadcast_add(&m.narrow(0, start, len)?)?
                .reshape((8, 4 * len, total))?;
        }
        let value = ops::softmax_last_dim(&scores)?
            .matmul(v)?
            .reshape((32, len, HEAD))?;
        parts.push(
            value
                .transpose(0, 1)?
                .contiguous()?
                .reshape((len, 32 * HEAD))?,
        );
    }
    Ok(Tensor::cat(&parts, 0)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::DType;

    #[test]
    fn qwen_heads_share_values_and_ignore_future_tokens() -> Result<()> {
        let zeros = |n| Tensor::zeros((n, 2, HEAD), DType::F32, &Device::Cpu);
        let q = zeros(32)?;
        let k = zeros(8)?;
        let v = Tensor::from_vec(
            (0..16)
                .flat_map(|i| std::iter::repeat_n(i as f32, HEAD))
                .collect(),
            (8, 2, HEAD),
            &Device::Cpu,
        )?;
        let mask = Tensor::new(&[[0f32, f32::NEG_INFINITY], [0., 0.]], &Device::Cpu)?;
        let y = grouped_attention(&q, &k, &v, Some(&mask))?.to_vec2::<f32>()?;
        for head in 0..32 {
            let base = (2 * (head / 4)) as f32;
            assert_eq!(y[0][head * HEAD], base);
            assert_eq!(y[1][head * HEAD], base + 0.5);
        }
        Ok(())
    }

    #[test]
    fn seeded_sampling_repeats() -> Result<()> {
        let scores: Vec<_> = (0..80).map(|i| i as f32 / 12.).collect();
        let draw = || {
            let mut rng = StdRng::seed_from_u64(42);
            (0..24)
                .map(|_| sample(&scores, &mut rng))
                .collect::<Result<Vec<_>>>()
        };
        assert_eq!(draw()?, draw()?);
        Ok(())
    }
}
