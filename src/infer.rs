use crate::model::Gpt;
use crate::rng::Rng;
use crate::tokenizer::Tokenizer;

/// Generate samples from the (trained) model.
pub fn generate(
    model: &Gpt,
    tokenizer: &Tokenizer,
    rng: &mut Rng,
    block_size: usize,
    temperature: f64,
    num_samples: usize,
) {
    println!("\n--- inference (new, hallucinated samples) ---");

    for sample_idx in 0..num_samples {
        let (mut keys, mut vals) = model.empty_kv_cache();
        let mut token_id = tokenizer.bos();
        let mut sample = String::new();

        for pos_id in 0..block_size {
            let logits = model.forward(token_id, pos_id, &mut keys, &mut vals);
            
            // Temperature scaling
            // logits is [Vocab] Tensor.
            // scaled = logits * (1.0 / temp)
            let scaled = logits.mul_scalar(1.0 / temperature as f32);
            let probs = scaled.softmax();
            
            // Extract data to host
            let weights: Vec<f64> = probs.data().iter().map(|&x| x as f64).collect();

            token_id = rng.weighted_choice(&weights);
            if token_id == tokenizer.bos() {
                break;
            }
            sample.push(tokenizer.decode(token_id));
        }

        println!("sample {:2}: {sample}", sample_idx + 1);
    }
}
