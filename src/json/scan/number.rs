//! Numbers: parsing into `Num` and skipping.

use super::{JsonError, Num, Scanner};

impl Scanner<'_> {
    /// Read a number starting at the current byte (`-` or a digit).
    #[inline]
    pub(crate) fn parse_number(&mut self) -> Result<Num, JsonError> {
        let start = self.i;
        let neg = self.peek() == Some(b'-');
        if neg {
            self.i += 1;
        }
        let digits = self.i;
        let mut n: u64 = 0;
        let mut overflow = false;
        match self.peek() {
            Some(b'0') => {
                self.i += 1;
                if matches!(self.peek(), Some(b'0'..=b'9')) {
                    return Err(self.err("invalid number"));
                }
            }
            Some(b'1'..=b'9') => {
                while let Some(c @ b'0'..=b'9') = self.peek() {
                    self.i += 1;
                    let d = (c - b'0') as u64;
                    match n.checked_mul(10).and_then(|m| m.checked_add(d)) {
                        Some(m) => n = m,
                        None => overflow = true,
                    }
                }
            }
            None => return Err(self.err("EOF while parsing a value")),
            _ => return Err(self.err("invalid number")),
        }
        let mut float = overflow;
        // decimal exponent of `n` once fraction digits are folded into it
        let mut exp10: i64 = 0;
        if self.peek() == Some(b'.') {
            self.i += 1;
            let frac = self.i;
            self.digits()?;
            float = true;
            for &c in &self.b[frac..self.i] {
                match n
                    .checked_mul(10)
                    .and_then(|m| m.checked_add((c - b'0') as u64))
                {
                    Some(m) => n = m,
                    None => overflow = true,
                }
            }
            exp10 = -((self.i - frac) as i64);
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.i += 1;
            let sign = match self.peek() {
                Some(b'-') => {
                    self.i += 1;
                    -1
                }
                Some(b'+') => {
                    self.i += 1;
                    1
                }
                _ => 1,
            };
            let e = self.i;
            self.digits()?;
            float = true;
            let mut v: i64 = 0;
            for &c in &self.b[e..self.i] {
                v = (v * 10 + (c - b'0') as i64).min(1 << 20);
            }
            exp10 += sign * v;
        }
        if float {
            if !overflow && let Some(v) = exact_float(n, exp10) {
                return Ok(Num::F(if neg { -v } else { v }));
            }
            return self.float(start);
        }
        debug_assert!(self.i > digits);
        Ok(if !neg {
            Num::U(n)
        } else {
            let v = (n as i64).wrapping_neg();
            if v >= 0 {
                Num::F(-(n as f64))
            } else {
                Num::I(v)
            }
        })
    }

    fn digits(&mut self) -> Result<(), JsonError> {
        match self.peek() {
            Some(b'0'..=b'9') => {}
            None => return Err(self.err("EOF while parsing a value")),
            Some(_) => return Err(self.err("invalid number")),
        }
        while let Some(b'0'..=b'9') = self.peek() {
            self.i += 1;
        }
        Ok(())
    }

    #[cold]
    fn float(&mut self, start: usize) -> Result<Num, JsonError> {
        let text = self.slice_str(start, self.i);
        let v: f64 = text.parse().map_err(|_| self.err("invalid number"))?;
        if v.is_infinite() {
            return Err(self.err("number out of range"));
        }
        Ok(Num::F(v))
    }

    pub(crate) fn skip_number(&mut self) -> Result<(), JsonError> {
        if self.peek() == Some(b'-') {
            self.i += 1;
        }
        match self.peek() {
            Some(b'0') => {
                self.i += 1;
                if matches!(self.peek(), Some(b'0'..=b'9')) {
                    return Err(self.err("invalid number"));
                }
            }
            Some(b'1'..=b'9') => {
                while let Some(b'0'..=b'9') = self.peek() {
                    self.i += 1;
                }
            }
            None => return Err(self.err("EOF while parsing a value")),
            _ => return Err(self.err("invalid number")),
        }
        if self.peek() == Some(b'.') {
            self.i += 1;
            self.digits()?;
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.i += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.i += 1;
            }
            self.digits()?;
        }
        Ok(())
    }
}

const POW10: [f64; 23] = [
    1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16,
    1e17, 1e18, 1e19, 1e20, 1e21, 1e22,
];

/// `m * 10^e` when both factors are exact in an f64 (m < 2^53, |e| <= 22):
/// one multiply or divide then rounds once, so the result equals a full
/// correctly rounded parse.
#[inline]
fn exact_float(m: u64, e: i64) -> Option<f64> {
    if m >= 1 << 53 || !(-22..=22).contains(&e) {
        return None;
    }
    let m = m as f64;
    Some(if e < 0 {
        m / POW10[(-e) as usize]
    } else {
        m * POW10[e as usize]
    })
}

#[cfg(test)]
mod tests {
    use super::super::{Num, Scanner};

    fn ours(text: &str) -> f64 {
        match Scanner::new(text.as_bytes()).parse_number().unwrap() {
            Num::F(v) => v,
            Num::U(n) => n as f64,
            Num::I(n) => n as f64,
        }
    }

    fn check(text: &str) {
        let want: f64 = text.parse().unwrap();
        let got = ours(text);
        assert_eq!(got.to_bits(), want.to_bits(), "{text}: {got:e} vs {want:e}");
    }

    #[test]
    fn exact_path_matches_core_bit_for_bit() {
        for t in [
            "0.0",
            "-0.0",
            "1234.5",
            "98765.25",
            "0.1",
            "0.3",
            "-2.5e-3",
            "1e22",
            "1e-22",
            "1e23",
            "1e-23",
            "9007199254740991.0",
            "9007199254740992.0",
            "9007199254740993.0",
            "900719925474099.1",
            "123456789012345678901234567890.5",
            "1.7976931348623157e308",
            "5e-324",
            "2.2250738585072014e-308",
            "0.000000000000000000001",
            "1E+5",
            "1e-0",
            "12.3400000000000000000",
            "1e999999999999",
        ] {
            if t.parse::<f64>().unwrap().is_finite() {
                check(t);
            }
        }
    }

    #[test]
    fn random_short_decimals_match_core() {
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        for _ in 0..200_000 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let int = x % 10_000_000;
            let frac_digits = (x >> 24) % 12;
            let frac = (x >> 32) % 10u64.pow(frac_digits as u32).max(1);
            let exp = ((x >> 48) % 61) as i64 - 30;
            let sign = if x >> 63 == 1 { "-" } else { "" };
            check(&format!(
                "{sign}{int}.{frac:0w$}",
                w = frac_digits.max(1) as usize
            ));
            check(&format!(
                "{sign}{int}.{frac:0w$}e{exp}",
                w = frac_digits.max(1) as usize
            ));
        }
    }
}
