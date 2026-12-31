//! Pure bounded real-time buffer and ring helpers for AudioForge DSP stages.
//!
//! RT regions must not grow repo-owned buffers, block on locks, format/log, or
//! call convenience APIs that allocate returned vectors.

/// Target sample rate for internal DSP processing.
pub const TARGET_SAMPLE_RATE: u32 = 48_000;

pub struct FixedAudioBuffer<T, const N: usize> {
    data: Vec<T>,
    len: usize,
}

impl<T: Copy + Default, const N: usize> FixedAudioBuffer<T, N> {
    pub fn new() -> Self {
        let mut data = Vec::with_capacity(N);
        data.resize(N, T::default());
        Self { data, len: 0 }
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        N
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn remaining(&self) -> usize {
        N.saturating_sub(self.len)
    }

    #[inline]
    pub fn clear(&mut self) {
        self.len = 0;
    }

    #[inline]
    pub fn as_slice(&self) -> &[T] {
        &self.data[..self.len]
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.data[..self.len]
    }

    #[inline]
    pub fn as_mut_capacity_slice(&mut self) -> &mut [T] {
        &mut self.data[..]
    }

    #[inline]
    pub fn push(&mut self, value: T) -> bool {
        if self.len == N {
            return false;
        }
        self.data[self.len] = value;
        self.len += 1;
        true
    }

    pub fn extend_from_slice(&mut self, values: &[T]) -> usize {
        let written = values.len().min(self.remaining());
        if written > 0 {
            let end = self.len + written;
            self.data[self.len..end].copy_from_slice(&values[..written]);
            self.len = end;
        }
        written
    }

    pub fn set_len_zeroed(&mut self, len: usize) -> bool {
        if len > N {
            return false;
        }
        if len > self.len {
            self.data[self.len..len].fill(T::default());
        }
        self.len = len;
        true
    }
}

impl<T: Copy + Default, const N: usize> Default for FixedAudioBuffer<T, N> {
    fn default() -> Self {
        Self::new()
    }
}

pub struct FixedAudioRing<T, const N: usize> {
    data: Vec<T>,
    head: usize,
    len: usize,
}

impl<T: Copy + Default, const N: usize> FixedAudioRing<T, N> {
    pub fn new() -> Self {
        let mut data = Vec::with_capacity(N);
        data.resize(N, T::default());
        Self {
            data,
            head: 0,
            len: 0,
        }
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        N
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn remaining(&self) -> usize {
        N.saturating_sub(self.len)
    }

    #[inline]
    pub fn clear(&mut self) {
        self.head = 0;
        self.len = 0;
    }

    pub fn push_slice(&mut self, values: &[T]) -> usize {
        let written = values.len().min(self.remaining());
        for (offset, value) in values.iter().take(written).copied().enumerate() {
            let idx = (self.head + self.len + offset) % N;
            self.data[idx] = value;
        }
        self.len += written;
        written
    }

    pub fn push(&mut self, value: T) -> bool {
        if self.len == N {
            return false;
        }
        let idx = (self.head + self.len) % N;
        self.data[idx] = value;
        self.len += 1;
        true
    }

    pub fn pop_into(&mut self, output: &mut [T]) -> usize {
        let count = output.len().min(self.len);
        for (offset, sample) in output.iter_mut().take(count).enumerate() {
            let idx = (self.head + offset) % N;
            *sample = self.data[idx];
        }
        self.head = (self.head + count) % N;
        self.len -= count;
        if self.len == 0 {
            self.head = 0;
        }
        count
    }

    /// Copy up to `output.len()` values that start `skip` values behind the
    /// front, leaving them queued.
    pub fn peek_into(&self, skip: usize, output: &mut [T]) -> usize {
        let count = output.len().min(self.len.saturating_sub(skip));
        for (offset, sample) in output.iter_mut().take(count).enumerate() {
            *sample = self.data[(self.head + skip + offset) % N];
        }
        count
    }
}

impl<T: Copy + Default, const N: usize> Default for FixedAudioRing<T, N> {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_peek_reads_ahead_without_consuming() {
        let mut ring = FixedAudioRing::<u32, 4>::new();
        ring.push_slice(&[1, 2, 3]);
        let mut out = [0; 2];
        assert_eq!(ring.peek_into(1, &mut out), 2);
        assert_eq!(out, [2, 3]);
        assert_eq!(ring.peek_into(2, &mut out), 1);
        assert_eq!(ring.peek_into(3, &mut out), 0);
        // Across the wrap of the ring.
        assert_eq!(ring.pop_into(&mut [0; 1]), 1);
        ring.push_slice(&[4, 5]);
        assert_eq!(ring.peek_into(2, &mut out), 2);
        assert_eq!(out, [4, 5]);
        assert_eq!(ring.len(), 4);
    }
}
