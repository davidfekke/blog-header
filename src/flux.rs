//! Text-to-image FLUX.2 Klein 4B. Sequence order throughout is text, then
//! raster-ordered image patches. A single conditional pass gives CFG = 1.
use crate::weights::Weights;
use anyhow::Result;
use candle_core::{Device, Tensor};
use candle_nn::{ops, rotary_emb};
use rand::{SeedableRng, rngs::StdRng};
use rand_distr::{Distribution, StandardNormal};
use std::path::Path;

const D: usize = 3072;
const HEAD: usize = 128;
const HEADS: usize = D / HEAD;
const DOUBLE: usize = 5;
const SINGLE: usize = 20;
pub const STEPS: usize = 4;
pub const BLOCKS: usize = DOUBLE + SINGLE;

fn schedule(patches: usize) -> [f64; STEPS + 1] {
    // FLUX.2 empirical shift, interpolated between the 10 and 200 step fits.
    let n = patches as f64;
    let mu200 = 0.00016927 * n + 0.45666666;
    let mu10 = 8.73809524e-5 * n + 1.89833333;
    let mu = if patches > 4300 {
        mu200
    } else {
        mu10 + (mu200 - mu10) * (STEPS as f64 - 10.) / 190.
    };
    std::array::from_fn(|i| {
        let t = (STEPS - i) as f64 / STEPS as f64;
        t / (t + (1. - t) * (-mu).exp())
    })
}

fn time_embedding(time: f64) -> Result<Tensor> {
    let angles: Vec<_> = (0..128)
        .map(|i| (time * 1000. * 10000f64.powf(-(i as f64) / 128.)) as f32)
        .collect();
    let t = Tensor::from_vec(angles, (1, 128), &Device::Cpu)?;
    Ok(Tensor::cat(&[t.cos()?, t.sin()?], 1)?)
}

struct Positions {
    cos: Tensor,
    sin: Tensor,
}

impl Positions {
    fn new(tokens: usize, rows: usize, cols: usize) -> Result<Self> {
        let n = tokens + rows * cols;
        let mut angles = Vec::with_capacity(n * 64);
        for i in 0..n {
            // 32 rotary dimensions each for time, row, column and token.
            let coords = if i < tokens {
                [0, 0, 0, i]
            } else {
                [0, (i - tokens) / cols, (i - tokens) % cols, 0]
            };
            for p in coords {
                for j in 0..16 {
                    angles.push(p as f32 * 2000f32.powf(-(j as f32) / 16.));
                }
            }
        }
        let t = Tensor::from_vec(angles, (n, 64), &Device::Cpu)?;
        Ok(Self {
            cos: t.cos()?,
            sin: t.sin()?,
        })
    }

    fn rotate(&self, x: &Tensor) -> Result<Tensor> {
        let h = x.transpose(0, 1)?.contiguous()?.unsqueeze(0)?;
        Ok(rotary_emb::rope_i(&h, &self.cos, &self.sin)?.squeeze(0)?)
    }
}

// Group several heads per GEMM, bounding the temporary attention matrix.
// The VAE uses the same operation with a single, longer sequence.
pub fn attention(q: &Tensor, k: &Tensor, v: &Tensor) -> Result<Tensor> {
    let (heads, n, d) = q.dims3()?;
    let heads_per_group = (12_582_912 / (n * n)).clamp(1, heads);
    let query_rows = (12_582_912 / (n * heads_per_group)).clamp(1, n);
    let mut groups = Vec::new();
    for i in (0..heads).step_by(heads_per_group) {
        let count = (heads - i).min(heads_per_group);
        let k = k.narrow(0, i, count)?.t()?;
        let v = v.narrow(0, i, count)?;
        let mut rows = Vec::new();
        for start in (0..n).step_by(query_rows) {
            let height = (n - start).min(query_rows);
            let q = q
                .narrow(0, i, count)?
                .narrow(1, start, height)?
                .contiguous()?;
            let logits = q.matmul(&k)?.affine(1. / (d as f64).sqrt(), 0.)?;
            rows.push(ops::softmax_last_dim(&logits)?.matmul(&v)?);
        }
        groups.push(Tensor::cat(&rows, 1)?);
    }
    Ok(Tensor::cat(&groups, 0)?
        .transpose(0, 1)?
        .contiguous()?
        .reshape((n, heads * d))?)
}

struct Qkv {
    q: Tensor,
    k: Tensor,
    v: Tensor,
}
struct Flux {
    w: Weights,
    positions: Positions,
    text: Tensor,
}

fn modulate(x: &Tensor, params: &[Tensor]) -> Result<Tensor> {
    let scale = (&params[1] + 1.)?.flatten_all()?;
    let shift = params[0].flatten_all()?;
    Ok(ops::layer_norm(&x.contiguous()?, &scale, &shift, 1e-6)?)
}

impl Flux {
    fn qkv(&self, name: &str, x: &Tensor) -> Result<Qkv> {
        let n = x.dim(0)?;
        let part = |i| {
            x.narrow(1, i * D, D)?
                .contiguous()?
                .reshape((n, HEADS, HEAD))
        };
        Ok(Qkv {
            q: self
                .w
                .norm(&format!("{name}.norm.query_norm.scale"), &part(0)?)?,
            k: self
                .w
                .norm(&format!("{name}.norm.key_norm.scale"), &part(1)?)?,
            v: part(2)?,
        })
    }

    fn attend(&self, x: Qkv) -> Result<Tensor> {
        let q = self.positions.rotate(&x.q)?;
        let k = self.positions.rotate(&x.k)?;
        attention(&q, &k, &x.v.transpose(0, 1)?.contiguous()?)
    }

    fn double_proj(&self, name: &str, x: &Tensor, m: &[Tensor]) -> Result<Qkv> {
        let a = self
            .w
            .linear(&format!("{name}_attn.qkv"), &modulate(x, m)?)?;
        self.qkv(&format!("{name}_attn"), &a)
    }

    fn residual(&self, name: &str, x: &Tensor, attn: &Tensor, m: &[Tensor]) -> Result<Tensor> {
        let h = self.w.linear(&format!("{name}_attn.proj"), attn)?;
        let x = (x + h.broadcast_mul(&m[2])?)?;
        let h = self
            .w
            .linear(&format!("{name}_mlp.0"), &modulate(&x, &m[3..])?)?;
        let h = self.w.linear(&format!("{name}_mlp.2"), &ops::swiglu(&h)?)?;
        Ok((x + h.broadcast_mul(&m[5])?)?)
    }

    fn predict(&self, patches: &Tensor, time: f64, mut tick: impl FnMut(usize)) -> Result<Tensor> {
        let t = self
            .w
            .linear("time_in.in_layer", &time_embedding(time)?)?
            .silu()?;
        let t = self.w.linear("time_in.out_layer", &t)?.silu()?;
        let params =
            |name, count| -> Result<Vec<Tensor>> { Ok(self.w.linear(name, &t)?.chunk(count, 1)?) };
        let image_mod = params("double_stream_modulation_img.lin", 6)?;
        let text_mod = params("double_stream_modulation_txt.lin", 6)?;
        let single_mod = params("single_stream_modulation.lin", 3)?;
        let final_mod = params("final_layer.adaLN_modulation.1", 2)?;
        let mut img = self.w.linear("img_in", patches)?;
        let mut txt = self.text.clone();
        let tokens = txt.dim(0)?;
        let pixels = img.dim(0)?;
        for i in 0..DOUBLE {
            let img_name = format!("double_blocks.{i}.img");
            let txt_name = format!("double_blocks.{i}.txt");
            let a = self.double_proj(&txt_name, &txt, &text_mod)?;
            let b = self.double_proj(&img_name, &img, &image_mod)?;
            let joint = Qkv {
                q: Tensor::cat(&[a.q, b.q], 0)?,
                k: Tensor::cat(&[a.k, b.k], 0)?,
                v: Tensor::cat(&[a.v, b.v], 0)?,
            };
            let attn = self.attend(joint)?;
            txt = self.residual(&txt_name, &txt, &attn.narrow(0, 0, tokens)?, &text_mod)?;
            img = self.residual(
                &img_name,
                &img,
                &attn.narrow(0, tokens, pixels)?,
                &image_mod,
            )?;
            tick(i + 1);
        }
        let mut x = Tensor::cat(&[txt, img], 0)?;
        for i in 0..SINGLE {
            let name = format!("single_blocks.{i}");
            let h = self
                .w
                .linear(&format!("{name}.linear1"), &modulate(&x, &single_mod)?)?;
            let attn = self.attend(self.qkv(&name, &h)?)?;
            let fc = ops::swiglu(&h.narrow(1, 3 * D, 6 * D)?.contiguous()?)?;
            let h = self
                .w
                .linear(&format!("{name}.linear2"), &Tensor::cat(&[attn, fc], 1)?)?;
            x = (x + h.broadcast_mul(&single_mod[2])?)?;
            tick(DOUBLE + i + 1);
        }
        let img = modulate(&x.narrow(0, tokens, pixels)?, &final_mod)?;
        self.w.linear("final_layer.linear", &img)
    }
}

pub enum Update {
    Block(usize, usize),
    Prediction(usize, Tensor),
}

// The intermediate Euler states still contain injected noise. Extrapolate
// this step's velocity to t = 0 for display, leaving the sampler untouched.
fn prediction(x: &Tensor, velocity: &Tensor, t: f64) -> Result<Tensor> {
    Ok((x + velocity.affine(-t, 0.)?)?)
}

pub fn generate(
    path: &Path,
    context: &Tensor,
    width: usize,
    height: usize,
    seed: u64,
    previews: bool,
    mut progress: impl FnMut(Update),
) -> Result<Tensor> {
    let rows = height / 16;
    let cols = width / 16;
    let count = rows * cols;
    let (w, _) = Weights::load(path, "flux")?;
    let model = Flux {
        positions: Positions::new(context.dim(0)?, rows, cols)?,
        text: w.linear("txt_in", context)?,
        w,
    };
    let mut rng = StdRng::seed_from_u64(seed);
    let noise: Vec<f32> = (0..count * 128)
        .map(|_| StandardNormal.sample(&mut rng))
        .collect();
    let mut x = Tensor::from_vec(noise, (count, 128), &Device::Cpu)?;
    // Euler integration of the rectified flow from noise (t=1) to artwork (t=0).
    for (i, pair) in schedule(count).windows(2).enumerate() {
        let step = i + 1;
        progress(Update::Block(step, 0));
        let velocity = model.predict(&x, pair[0], |b| progress(Update::Block(step, b)))?;
        if previews && step < STEPS {
            let clean = prediction(&x, &velocity, pair[0])?.reshape((rows, cols, 128))?;
            progress(Update::Prediction(step, clean));
        }
        x = (x + velocity.affine(pair[1] - pair[0], 0.)?)?;
    }
    Ok(x.reshape((rows, cols, 128))?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preview_projects_to_zero_without_changing_the_sampler() -> Result<()> {
        let x = Tensor::new(&[1f32, -1.], &Device::Cpu)?;
        let v = Tensor::new(&[2f32, 4.], &Device::Cpu)?;
        assert_eq!(prediction(&x, &v, 0.75)?.to_vec1::<f32>()?, [-0.5, -4.]);
        assert_eq!(x.to_vec1::<f32>()?, [1., -1.]);
        Ok(())
    }

    #[test]
    fn default_schedule() {
        let ts = schedule(2048);
        assert_eq!(ts[0], 1.);
        assert_eq!(ts[STEPS], 0.);
        assert!(ts.windows(2).all(|w| w[0] > w[1]));
        assert!((ts[2] - 0.892).abs() < 0.002);
    }
}
