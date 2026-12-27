//! Native CPU decode for 2–4 independent ordinary Qwen3 sequences.
//! Keep each request's own position and scratch. Visit a weight row once per
//! group and apply the existing quantized dot kernel to each activation.
use super::{FeedForward, Model, Sequence, Step, Tensor, math};
use anyhow::{Result, ensure};

type Lane<'a> = (&'a mut Sequence, u32, &'a mut Step);
type Column<'a> = (&'a [f32], &'a mut [f32]);

fn project_rows(
    tensor: &Tensor<'_>, start: usize, height: usize, grain: usize, lanes: &mut [Column<'_>],
) -> Result<()> {
    if height > grain {
        let mid = height / 2;
        let (mut left, mut right): (Vec<_>, Vec<_>) = lanes.iter_mut().map(|(input, output)| {
            let (a, b) = output.split_at_mut(mid);
            ((*input, a), (*input, b))
        }).unzip();
        let (a, b) = rayon::join(
            || project_rows(tensor, start, mid, grain, &mut left),
            || project_rows(tensor, start + mid, height - mid, grain, &mut right),
        );
        a?;
        return b;
    }
    let stride = tensor.quant_type().row_bytes(tensor.width())?;
    for i in 0..height {
        let offset = (start + i) * stride;
        let weights = &tensor.bytes()[offset..offset + stride];
        for (input, output) in lanes.iter_mut() {
            output[i] = crate::quant::dot_finite_input(tensor.quant_type(), weights, input)?;
        }
    }
    Ok(())
}

fn project<'a>(tensor: Tensor<'_>, lanes: impl Iterator<Item = Column<'a>>) -> Result<()> {
    let mut lanes: Vec<_> = lanes.collect();
    for (input, output) in &lanes {
        ensure!(input.len() == tensor.width() && output.len() == tensor.rows(),
            "incorrect batch projection shape");
        math::finite(input, "batch projection input")?;
    }
    let stride = tensor.quant_type().row_bytes(tensor.width())?;
    ensure!(stride.checked_mul(tensor.rows()) == Some(tensor.bytes().len()),
        "incomplete batch weight matrix");
    let grain = if tensor.width() < 256 { tensor.rows() } else {
        tensor.rows().div_ceil(rayon::current_num_threads()).max(64)
    };
    project_rows(&tensor, 0, tensor.rows(), grain, &mut lanes)
}

impl Model {
    /// Validate every row first. Positions advance together only after the
    /// last projection succeeds. A failed batch may safely be retried singly.
    pub(crate) fn decode_batch(&self, lanes: &mut [Lane<'_>]) -> Result<()> {
        ensure!((2..=4).contains(&lanes.len()), "expected two to four decode rows");
        ensure!(matches!(self.config.architecture.as_str(), "qwen3" | "qwen3moe")
            && self.executor_name() == "cpu", "unsupported batch execution");
        for (seq, token, _) in lanes.iter() {
            self.validate_tokens(seq, &[*token])?;
        }
        let result = self.forward_batch(lanes);
        for (seq, _, _) in lanes {
            if result.is_err() {
                seq.rewind(seq.position);
            } else {
                seq.position += 1;
            }
        }
        result
    }

    fn forward_batch(&self, lanes: &mut [Lane<'_>]) -> Result<()> {
        let c = &self.config;
        for (seq, token, _) in lanes.iter_mut() {
            self.begin_token(seq, *token)?;
        }
        macro_rules! projection {
            ($name:expr, $input:ident, $output:ident) => {
                project(self.source.tensor($name)?, lanes.iter_mut().map(|(seq, _, _)| {
                    let s = &mut seq.scratch;
                    (s.$input.as_slice(), s.$output.as_mut_slice())
                }))?
            };
        }
        for (i, layer) in self.layers.iter().enumerate() {
            for (seq, _, _) in lanes.iter_mut() {
                let s = &mut seq.scratch;
                math::rms_norm(&s.residual, &layer.attention_norm, c.rms_epsilon, &mut s.normalized)?;
            }
            projection!(&layer.query, normalized, query);
            projection!(&layer.key, normalized, key);
            projection!(&layer.value, normalized, value);
            for (seq, _, _) in lanes.iter_mut() {
                let seq = &mut **seq;
                self.attend(layer, &mut seq.layers[i], &mut seq.scratch, seq.position)?;
            }
            projection!(&layer.attention_output, attention, projected);
            for (seq, _, _) in lanes.iter_mut() {
                let s = &mut seq.scratch;
                math::residual_add(&mut s.residual, &s.projected)?;
                math::rms_norm(&s.residual, &layer.feed_forward_norm, c.rms_epsilon, &mut s.normalized)?;
            }
            match &layer.feed_forward {
                FeedForward::Dense { gate, up, down } => {
                    for (seq, _, _) in lanes.iter_mut() {
                        seq.scratch.gate.resize(c.feed_forward_length, 0.0);
                        seq.scratch.up.resize(c.feed_forward_length, 0.0);
                    }
                    projection!(gate, normalized, gate);
                    projection!(up, normalized, up);
                    for (seq, _, _) in lanes.iter_mut() {
                        let s = &mut seq.scratch;
                        math::swiglu(&mut s.gate, &s.up)?;
                    }
                    projection!(down, gate, projected);
                }
                FeedForward::Moe { .. } => {
                    // Routing and leases stay request-local, including every expert.
                    for (seq, _, _) in lanes.iter_mut() {
                        self.feed_forward(layer, &mut seq.scratch, true)?;
                    }
                }
            }
            for (seq, _, _) in lanes.iter_mut() {
                let s = &mut seq.scratch;
                math::residual_add(&mut s.residual, &s.projected)?;
            }
        }
        for (seq, _, out) in lanes.iter_mut() {
            out.hidden.resize(c.embedding_length, 0.0);
            out.logits.resize(self.vocab_size(), 0.0);
            math::rms_norm(&seq.scratch.residual, &self.output_norm, c.rms_epsilon, &mut out.hidden)?;
        }
        project(self.source.tensor(&self.output_tensor)?, lanes.iter_mut().map(|(_, _, out)| {
            let out = &mut **out;
            (out.hidden.as_slice(), out.logits.as_mut_slice())
        }))?;
        for (_, _, out) in lanes.iter() {
            math::finite(&out.logits, "batched language-model logits")?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::Gguf;

    #[test]
    fn split_projection_matches_independent_matrix_products() -> Result<()> {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-qwen3.gguf");
        let source = Gguf::open(path)?;
        let tensor = source.tensor("token_embd.weight")?;
        let a = vec![0.25; tensor.width()];
        let b: Vec<_> = (0..tensor.width()).map(|i| (i % 7) as f32 - 3.0).collect();
        let mut x = vec![f32::NAN; tensor.rows()];
        let mut y = x.clone();
        // Force recursive row splits even for the narrow CPU fixture.
        assert!(tensor.rows() > 3);
        project_rows(&tensor, 0, tensor.rows(), 3, &mut [(&a, &mut x), (&b, &mut y)])?;
        assert_eq!(x, tensor.matvec(&a)?);
        assert_eq!(y, tensor.matvec(&b)?);
        Ok(())
    }
}
