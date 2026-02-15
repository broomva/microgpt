/// Character-level tokenizer.
/// Maps each unique character in the dataset to a token id (0..n-1),
/// with a special BOS (Beginning of Sequence) token appended at index n.
pub struct Tokenizer {
    chars: Vec<char>,
    bos: usize,
}

impl Tokenizer {
    /// Build a tokenizer from the full set of documents.
    /// Discovers all unique characters, sorts them, and assigns ids.
    pub fn from_docs(docs: &[&str]) -> Self {
        let mut chars: Vec<char> = docs.iter().flat_map(|d| d.chars()).collect();
        chars.sort();
        chars.dedup();
        let bos = chars.len();
        Self { chars, bos }
    }

    pub fn vocab_size(&self) -> usize {
        self.chars.len() + 1 // +1 for BOS
    }

    pub fn bos(&self) -> usize {
        self.bos
    }

    /// Encode a single character to its token id.
    pub fn encode_char(&self, ch: char) -> usize {
        self.chars
            .iter()
            .position(|&c| c == ch)
            .unwrap_or_else(|| panic!("Character '{ch}' not in vocabulary"))
    }

    /// Decode a token id back to a character.
    /// Panics if the id is BOS or out of range.
    pub fn decode(&self, id: usize) -> char {
        self.chars[id]
    }

    /// Tokenize a document: wraps it with BOS on both sides.
    /// Returns `[BOS, c0, c1, ..., cn, BOS]`
    pub fn encode_doc(&self, doc: &str) -> Vec<usize> {
        let mut tokens = Vec::with_capacity(doc.len() + 2);
        tokens.push(self.bos);
        for ch in doc.chars() {
            tokens.push(self.encode_char(ch));
        }
        tokens.push(self.bos);
        tokens
    }
}
