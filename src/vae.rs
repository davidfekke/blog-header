//! FLUX.2 autoencoder decode path. The batch is always one image.
use anyhow::{Context, Result, ensure};
use candle_core::{Device, Module, Storage, Tensor, safetensors};
use candle_nn::{GroupNorm, ops};
use std::{collections::HashMap, path::Path};

pub struct Decoder(HashMap<String, Tensor>);

impl Decoder {
    pub fn load(path: &Path) -> Result<Self> {
        Ok(Self(safetensors::load(path, &Device::Cpu)?))
    }

    fn get(&self, name: &str) -> Result<&Tensor> {
        self.0
            .get(name)
            .with_context(|| format!("missing VAE weight {name}"))
    }

    fn conv(&self, name: &str, x: &Tensor) -> Result<Tensor> {
        let w = self.get(&format!("decoder.{name}.weight"))?;
        let b = self.get(&format!("decoder.{name}.bias"))?;
        let y = if w.dim(2)? == 3 {
            conv3(x, w)?
        } else {
            x.conv2d(w, 0, 1, 1, 1)?
        };
        Ok(y.broadcast_add(&b.reshape((1, b.dim(0)?, 1, 1))?)?)
    }

    fn norm(&self, name: &str, x: &Tensor) -> Result<Tensor> {
        let w = self.get(&format!("decoder.{name}.weight"))?.clone();
        let b = self.get(&format!("decoder.{name}.bias"))?.clone();
        Ok(GroupNorm::new(w, b, x.dim(1)?, 32, 1e-6)?.forward(x)?)
    }

    fn resnet(&self, name: &str, x: Tensor) -> Result<Tensor> {
        let mut h = x.clone();
        for idx in 1..=2 {
            h = self.norm(&format!("{name}.norm{idx}"), &h)?.silu()?;
            h = self.conv(&format!("{name}.conv{idx}"), &h)?;
        }
        let skip = if x.dim(1)? == h.dim(1)? {
            x
        } else {
            self.conv(&format!("{name}.nin_shortcut"), &x)?
        };
        Ok((skip + h)?)
    }

    fn mid_attention(&self, x: &Tensor) -> Result<Tensor> {
        let (_, c, h, w) = x.dims4()?;
        let n = self.norm("mid.attn_1.norm", x)?;
        let projection = |s: &str| -> Result<Tensor> {
            Ok(self
                .conv(&format!("mid.attn_1.{s}"), &n)?
                .reshape((1, c, h * w))?
                .t()?
                .contiguous()?)
        };
        let y = crate::flux::attention(&projection("q")?, &projection("k")?, &projection("v")?)?;
        let y = y.t()?.contiguous()?.reshape((1, c, h, w))?;
        Ok((x + self.conv("mid.attn_1.proj_out", &y)?)?)
    }

    pub fn decode(
        &self,
        latent: &Tensor,
        mut progress: impl FnMut(usize, usize, usize),
    ) -> Result<Vec<u8>> {
        let (rows, cols, _) = latent.dims3()?;
        let std = (self.get("bn.running_var")? + 1e-4)?.sqrt()?;
        let z = latent
            .broadcast_mul(&std)?
            .broadcast_add(self.get("bn.running_mean")?)?;
        let z = z
            .permute((2, 0, 1))?
            .contiguous()?
            .reshape((1, 128, rows, cols))?;
        let z = ops::pixel_shuffle(&z, 2)?;
        let z = self.conv("post_quant_conv", &z)?;
        let mut x = self.conv("conv_in", &z)?;
        x = self.resnet("mid.block_1", x)?;
        x = self.mid_attention(&x)?;
        x = self.resnet("mid.block_2", x)?;
        for level in (0..4).rev() {
            let (_, _, h, w) = x.dims4()?;
            progress(4 - level, w, h);
            for i in 0..3 {
                x = self.resnet(&format!("up.{level}.block.{i}"), x)?;
            }
            if level > 0 {
                x = x.upsample_nearest2d(h * 2, w * 2)?;
                x = self.conv(&format!("up.{level}.upsample.conv"), &x)?;
            }
        }
        x = self.norm("norm_out", &x)?.silu()?;
        rgb_pixels(&self.conv("conv_out", &x)?)
    }
}

// Lower 3x3 neighborhoods to row tiles for Accelerate. Each tile reads the
// original full feature map (including the rows just outside its bounds), so
// padding is applied only at the outer image edges, never at tile seams.
fn conv3(x: &Tensor, kernel: &Tensor) -> Result<Tensor> {
    conv3_tiled(x, kernel, 16_777_216)
}

fn conv3_tiled(x: &Tensor, kernel: &Tensor, max_elements: usize) -> Result<Tensor> {
    let (b, c, h, w) = x.dims4()?;
    let (out, cin, kh, kw) = kernel.dims4()?;
    ensure!(
        b == 1 && c == cin && kh == 3 && kw == 3 && w >= 2,
        "invalid VAE convolution shape"
    );
    let kernel = kernel.reshape((out, 9 * c))?;
    let x = x.contiguous()?;
    let (storage, layout) = x.storage_and_layout();
    let Storage::Cpu(cpu) = &*storage else {
        anyhow::bail!("expected CPU tensor")
    };
    let data = &cpu.as_slice::<f32>()?[layout.start_offset()..];
    let mut output = vec![0f32; out * h * w];
    let tile = (max_elements / (9 * c * w)).max(1);
    for y in (0..h).step_by(tile) {
        let rows = (h - y).min(tile);
        let size = rows * w;
        let mut patch = vec![0f32; 9 * c * size];
        for channel in 0..c {
            for dy in 0..3 {
                for r in 0..rows {
                    let sy = y + r + dy;
                    if sy == 0 || sy > h {
                        continue;
                    }
                    let offset = (channel * h + sy - 1) * w;
                    let row = &data[offset..offset + w];
                    let left = (channel * 9 + dy * 3) * size + r * w;
                    let center = left + size;
                    let right = center + size;
                    patch[left + 1..left + w].copy_from_slice(&row[..w - 1]);
                    patch[center..center + w].copy_from_slice(row);
                    patch[right..right + w - 1].copy_from_slice(&row[1..]);
                }
            }
        }
        let inputs = Tensor::from_vec(patch, (9 * c, size), &Device::Cpu)?;
        let result = kernel.matmul(&inputs)?;
        let (storage, _) = result.storage_and_layout();
        let Storage::Cpu(cpu) = &*storage else {
            anyhow::bail!("expected CPU tensor")
        };
        for (i, row) in cpu.as_slice::<f32>()?.chunks_exact(size).enumerate() {
            let start = (i * h + y) * w;
            output[start..start + size].copy_from_slice(row);
        }
    }
    Ok(Tensor::from_vec(output, (1, out, h, w), &Device::Cpu)?)
}

fn rgb_pixels(image: &Tensor) -> Result<Vec<u8>> {
    let pixels = image
        .permute((0, 2, 3, 1))?
        .contiguous()?
        .flatten_all()?
        .to_vec1::<f32>()?;
    ensure!(
        pixels.iter().all(|p| p.is_finite()),
        "decoder produced invalid pixels"
    );
    Ok(pixels
        .into_iter()
        .map(|v| ((v + 1.) * 127.5).round().clamp(0., 255.) as u8)
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn tiled_convolution_matches_padded_convolution() -> Result<()> {
        let x = Tensor::arange(0f32, 60., &Device::Cpu)?.reshape((1, 2, 5, 6))?;
        let k = Tensor::arange(0f32, 54., &Device::Cpu)?.reshape((3, 2, 3, 3))?;
        let y = conv3_tiled(&x, &k, 2 * 9 * 2 * 6)?; // 2, 2, then 1 row
        let reference = x.conv2d(&k, 1, 1, 1, 1)?;
        assert_eq!((y - reference)?.abs()?.max_all()?.to_scalar::<f32>()?, 0.);
        Ok(())
    }
}
