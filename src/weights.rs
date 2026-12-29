//! A single copy of each quantized matrix. Expand one projection at a time for
//! Accelerate GEMM, but use the compressed matrix directly during token decode.
use anyhow::{Context, Result, ensure};
use candle_core::quantized::tokenizer::TokenizerFromGguf;
use candle_core::{
    Device, Module, Tensor,
    quantized::{QMatMul, gguf_file::Content},
};
use std::{collections::HashMap, fs::File, io::BufReader, path::Path};
use tokenizers::Tokenizer;

pub struct Weights(HashMap<String, QMatMul>);

impl Weights {
    pub fn load(path: &Path, arch: &str) -> Result<(Self, Option<Tokenizer>)> {
        let mut reader = BufReader::new(File::open(path)?);
        let header = Content::read(&mut reader)?;
        let model = header
            .metadata
            .get("general.architecture")
            .context("GGUF missing architecture")?
            .to_string()?;
        ensure!(model == arch, "expected {arch} GGUF, found {model}");
        let tokenizer = if arch == "qwen3" {
            ensure!(
                header.tensor_infos.contains_key("blk.35.ffn_down.weight")
                    && header
                        .tensor_infos
                        .get("token_embd.weight")
                        .is_some_and(|t| t.shape.dims() == [151936, 2560]),
                "expected Qwen3-4B weights"
            );
            Some(Tokenizer::from_gguf(&header)?)
        } else {
            ensure!(
                header
                    .tensor_infos
                    .get("txt_in.weight")
                    .is_some_and(|t| t.shape.dims() == [3072, 7680])
                    && header
                        .tensor_infos
                        .contains_key("single_blocks.19.linear1.weight"),
                "expected FLUX.2 Klein 4B weights in BFL format"
            );
            None
        };
        let mut names: Vec<_> = header.tensor_infos.iter().collect();
        names.sort_unstable_by_key(|(_, info)| info.offset);
        let mut map = HashMap::new();
        for (name, info) in names {
            let qt = info
                .read(&mut reader, header.tensor_data_offset, &Device::Cpu)
                .with_context(|| format!("reading {name}"))?;
            map.insert(name.clone(), QMatMul::from_qtensor(qt)?);
        }
        Ok((Self(map), tokenizer))
    }

    fn get(&self, name: &str) -> Result<&QMatMul> {
        self.0
            .get(name)
            .with_context(|| format!("missing weight {name}"))
    }

    pub fn embedding(&self, ids: &[u32]) -> Result<Tensor> {
        let ids = Tensor::new(ids, &Device::Cpu)?;
        Ok(self.get("token_embd.weight")?.embedding(&ids)?)
    }

    pub fn norm(&self, name: &str, x: &Tensor) -> Result<Tensor> {
        let QMatMul::Tensor(w) = self.get(name)? else {
            anyhow::bail!("expected unquantized norm {name}")
        };
        Ok(candle_nn::ops::rms_norm(&x.contiguous()?, w, 1e-6)?)
    }

    pub fn linear(&self, name: &str, x: &Tensor) -> Result<Tensor> {
        let w = self.get(&format!("{name}.weight"))?;
        let x = x.contiguous()?;
        if let QMatMul::QTensor(matrix) = w
            && x.dim(0)? > 1
        {
            return Ok(x.matmul(&matrix.dequantize(&Device::Cpu)?.t()?)?);
        }
        Ok(w.forward(&x)?)
    }
}
