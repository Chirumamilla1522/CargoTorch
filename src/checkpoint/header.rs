use super::CheckpointError;

const INVALID_JSON: CheckpointError = CheckpointError::Format("invalid checkpoint header JSON");

pub(super) struct Json<'a>(&'a str);

impl<'a> Json<'a> {
    pub(super) fn new(text: &'a str) -> Self {
        Self(text)
    }

    pub(super) fn end(&mut self) -> Result<(), CheckpointError> {
        self.whitespace();
        if self.0.is_empty() {
            Ok(())
        } else {
            Err(INVALID_JSON)
        }
    }

    pub(super) fn object(
        &mut self,
        mut field: impl FnMut(&mut Self, String) -> Result<(), CheckpointError>,
    ) -> Result<(), CheckpointError> {
        self.expect('{')?;
        if !self.take('}') {
            loop {
                let key = self.string()?;
                self.expect(':')?;
                field(self, key)?;
                if self.take('}') {
                    break;
                }
                self.expect(',')?;
            }
        }
        Ok(())
    }

    pub(super) fn sizes(&mut self) -> Result<Vec<usize>, CheckpointError> {
        self.expect('[')?;
        let mut sizes = Vec::new();
        if !self.take(']') {
            loop {
                self.whitespace();
                let end = self.0.bytes().take_while(u8::is_ascii_digit).count();
                let (digits, rest) = self.0.split_at(end);
                if digits.len() > 1 && digits.starts_with('0') {
                    return Err(INVALID_JSON);
                }
                sizes.push(digits.parse().map_err(|_| INVALID_JSON)?);
                self.0 = rest;
                if self.take(']') {
                    break;
                }
                self.expect(',')?;
            }
        }
        Ok(sizes)
    }

    pub(super) fn string(&mut self) -> Result<String, CheckpointError> {
        self.expect('"')?;
        let mut result = String::new();
        loop {
            let index = self
                .0
                .find(|character: char| {
                    character == '"' || character == '\\' || character <= '\u{1f}'
                })
                .ok_or(INVALID_JSON)?;
            let (chunk, rest) = self.0.split_at(index);
            result.push_str(chunk);
            let (token, rest) = rest.split_at(1);
            self.0 = rest;
            match token {
                "\"" => return Ok(result),
                "\\" => result.push(self.escape()?),
                _ => return Err(INVALID_JSON),
            }
        }
    }

    fn escape(&mut self) -> Result<char, CheckpointError> {
        let (token, rest) = self.0.split_at_checked(1).ok_or(INVALID_JSON)?;
        self.0 = rest;
        Ok(match token {
            "\"" => '"',
            "\\" => '\\',
            "/" => '/',
            "b" => '\u{8}',
            "f" => '\u{c}',
            "n" => '\n',
            "r" => '\r',
            "t" => '\t',
            "u" => {
                let first = self.hex_unit()?;
                let codepoint = if (0xd800..=0xdbff).contains(&first) {
                    self.0 = self.0.strip_prefix("\\u").ok_or(INVALID_JSON)?;
                    let second = self.hex_unit()?;
                    if !(0xdc00..=0xdfff).contains(&second) {
                        return Err(INVALID_JSON);
                    }
                    0x10000 + (first - 0xd800) * 0x400 + second - 0xdc00
                } else {
                    first
                };
                char::from_u32(codepoint).ok_or(INVALID_JSON)?
            }
            _ => return Err(INVALID_JSON),
        })
    }

    fn hex_unit(&mut self) -> Result<u32, CheckpointError> {
        let (digits, rest) = self.0.split_at_checked(4).ok_or(INVALID_JSON)?;
        if !digits.bytes().all(|digit| digit.is_ascii_hexdigit()) {
            return Err(INVALID_JSON);
        }
        self.0 = rest;
        u32::from_str_radix(digits, 16).map_err(|_| INVALID_JSON)
    }

    fn whitespace(&mut self) {
        self.0 = self.0.trim_start_matches([' ', '\n', '\r', '\t']);
    }

    fn take(&mut self, token: char) -> bool {
        self.whitespace();
        match self.0.strip_prefix(token) {
            Some(rest) => {
                self.0 = rest;
                true
            }
            None => false,
        }
    }

    fn expect(&mut self, token: char) -> Result<(), CheckpointError> {
        if self.take(token) {
            Ok(())
        } else {
            Err(INVALID_JSON)
        }
    }
}

pub(super) fn write_string(output: &mut String, string: &str) {
    use std::fmt::Write;

    output.push('"');
    for character in string.chars() {
        match character {
            '"' => output.push_str("\\\""),
            '\\' => output.push_str("\\\\"),
            '\u{0}'..='\u{1f}' => {
                write!(output, "\\u{:04x}", u32::from(character)).expect("writes to a string");
            }
            _ => output.push(character),
        }
    }
    output.push('"');
}
