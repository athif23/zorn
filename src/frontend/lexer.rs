#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TokenKind {
    // Structural
    ModuleHeader, // ----
    ModuleEnd,    // ====
    // Keywords
    Module,
    Extends,
    Constants,
    Variables,
    Unchanged,
    Except,
    If,
    Then,
    Else,
    Let,
    InKw,
    Case,
    Other,
    True,
    False,
    Subset,
    Domain,
    Choose,
    BigUnion,
    Enabled,
    Assume,
    Theorem,
    Instance,
    Local,
    // Symbols & Operators
    DefEq,      // ==
    Eq,         // =
    Neq,        // /= or #
    Lt,         // <
    Le,         // <= or =<
    Gt,         // >
    Ge,         // >=
    And,        // /\
    Or,         // \/
    Not,        // ~
    Implies,    // =>
    Iff,        // <=>
    LeadsTo,    // ~>
    Arrow,      // ->
    LArrow,     // <-
    Box,        // []
    Diamond,    // <>
    ColonColon, // ::
    Exists,     // \E
    Forall,     // \A
    InOp,       // \in
    NotInOp,    // \notin
    Cap,        // \cap
    Cup,        // \cup
    SubsetEq,   // \subseteq
    Backslash,  // \ (set minus)
    MapsTo,     // |->
    DotDot,     // ..
    Dot,        // .
    Plus,       // +
    Minus,      // -
    Star,       // *
    Percent,    // %
    Div,        // \div
    Times,      // \X or \times
    Prime,      // '
    Bang,       // !
    At,         // @
    Colon,      // :
    Comma,      // ,
    LParen,     // (
    RParen,     // )
    LBracket,   // [
    RBracket,   // ]
    LBrace,     // {
    RBrace,     // }
    LAngle,     // <<
    RAngle,     // >>
    // Literals & Identifiers
    Ident(String),
    Int(u64),
    Str(String),
    Eof,
}

#[derive(Debug, Clone)]
pub struct Token {
    pub kind: TokenKind,
    pub line: usize,
    pub col: usize,
}

pub fn tokenize(input: &str) -> Result<Vec<Token>, String> {
    let chars: Vec<char> = input.chars().collect();
    let n = chars.len();
    let mut i = 0;
    let mut line = 1;
    let mut col = 1;
    let mut tokens = Vec::new();

    while i < n {
        let c = chars[i];
        if c == '\n' {
            i += 1;
            line += 1;
            col = 1;
            continue;
        }
        if c.is_whitespace() {
            i += 1;
            col += 1;
            continue;
        }

        // Line comment: \*
        if c == '\\' && i + 1 < n && chars[i + 1] == '*' {
            while i < n && chars[i] != '\n' {
                i += 1;
                col += 1;
            }
            continue;
        }

        // Block comment: (* ... *)
        if c == '(' && i + 1 < n && chars[i + 1] == '*' {
            i += 2;
            col += 2;
            while i + 1 < n && !(chars[i] == '*' && chars[i + 1] == ')') {
                if chars[i] == '\n' {
                    line += 1;
                    col = 1;
                } else {
                    col += 1;
                }
                i += 1;
            }
            if i + 1 < n {
                i += 2;
                col += 2;
            }
            continue;
        }

        let start_line = line;
        let start_col = col;

        // Module header ----
        if c == '-'
            && i + 3 < n
            && chars[i + 1] == '-'
            && chars[i + 2] == '-'
            && chars[i + 3] == '-'
        {
            while i < n && chars[i] == '-' {
                i += 1;
                col += 1;
            }
            tokens.push(Token {
                kind: TokenKind::ModuleHeader,
                line: start_line,
                col: start_col,
            });
            continue;
        }

        // Module end ====
        if c == '='
            && i + 3 < n
            && chars[i + 1] == '='
            && chars[i + 2] == '='
            && chars[i + 3] == '='
        {
            while i < n && chars[i] == '=' {
                i += 1;
                col += 1;
            }
            tokens.push(Token {
                kind: TokenKind::ModuleEnd,
                line: start_line,
                col: start_col,
            });
            // In standard TLA+, everything after the closing `====` line is prose/comments.
            break;
        }

        // Multi-char operators
        if c == '|' && i + 2 < n && chars[i + 1] == '-' && chars[i + 2] == '>' {
            i += 3;
            col += 3;
            tokens.push(Token {
                kind: TokenKind::MapsTo,
                line: start_line,
                col: start_col,
            });
            continue;
        }
        if c == '-' && i + 1 < n && chars[i + 1] == '>' {
            i += 2;
            col += 2;
            tokens.push(Token {
                kind: TokenKind::Arrow,
                line: start_line,
                col: start_col,
            });
            continue;
        }
        if c == '~' && i + 1 < n && chars[i + 1] == '>' {
            i += 2;
            col += 2;
            tokens.push(Token {
                kind: TokenKind::LeadsTo,
                line: start_line,
                col: start_col,
            });
            continue;
        }
        if c == '[' && i + 1 < n && chars[i + 1] == ']' {
            i += 2;
            col += 2;
            tokens.push(Token {
                kind: TokenKind::Box,
                line: start_line,
                col: start_col,
            });
            continue;
        }
        if c == '=' && i + 1 < n && chars[i + 1] == '=' {
            i += 2;
            col += 2;
            tokens.push(Token {
                kind: TokenKind::DefEq,
                line: start_line,
                col: start_col,
            });
            continue;
        }
        if c == '=' && i + 1 < n && chars[i + 1] == '>' {
            i += 2;
            col += 2;
            tokens.push(Token {
                kind: TokenKind::Implies,
                line: start_line,
                col: start_col,
            });
            continue;
        }
        if c == '/' && i + 1 < n && chars[i + 1] == '\\' {
            i += 2;
            col += 2;
            tokens.push(Token {
                kind: TokenKind::And,
                line: start_line,
                col: start_col,
            });
            continue;
        }
        if c == '/' && i + 1 < n && chars[i + 1] == '=' {
            i += 2;
            col += 2;
            tokens.push(Token {
                kind: TokenKind::Neq,
                line: start_line,
                col: start_col,
            });
            continue;
        }
        if c == '\\' && i + 1 < n && chars[i + 1] == '/' {
            i += 2;
            col += 2;
            tokens.push(Token {
                kind: TokenKind::Or,
                line: start_line,
                col: start_col,
            });
            continue;
        }
        if c == '<' && i + 2 < n && chars[i + 1] == '=' && chars[i + 2] == '>' {
            i += 3;
            col += 3;
            tokens.push(Token {
                kind: TokenKind::Iff,
                line: start_line,
                col: start_col,
            });
            continue;
        }
        if c == '<' && i + 1 < n && chars[i + 1] == '>' {
            i += 2;
            col += 2;
            tokens.push(Token {
                kind: TokenKind::Diamond,
                line: start_line,
                col: start_col,
            });
            continue;
        }
        if c == '<' && i + 1 < n && chars[i + 1] == '-' {
            i += 2;
            col += 2;
            tokens.push(Token {
                kind: TokenKind::LArrow,
                line: start_line,
                col: start_col,
            });
            continue;
        }
        if c == '=' && i + 1 < n && chars[i + 1] == '<' {
            i += 2;
            col += 2;
            tokens.push(Token {
                kind: TokenKind::Le,
                line: start_line,
                col: start_col,
            });
            continue;
        }
        if c == ':' && i + 1 < n && chars[i + 1] == ':' {
            i += 2;
            col += 2;
            tokens.push(Token {
                kind: TokenKind::ColonColon,
                line: start_line,
                col: start_col,
            });
            continue;
        }
        if c == '<' && i + 1 < n && chars[i + 1] == '<' {
            i += 2;
            col += 2;
            tokens.push(Token {
                kind: TokenKind::LAngle,
                line: start_line,
                col: start_col,
            });
            continue;
        }
        if c == '>' && i + 1 < n && chars[i + 1] == '>' {
            i += 2;
            col += 2;
            tokens.push(Token {
                kind: TokenKind::RAngle,
                line: start_line,
                col: start_col,
            });
            continue;
        }
        if c == '<' && i + 1 < n && chars[i + 1] == '=' {
            i += 2;
            col += 2;
            tokens.push(Token {
                kind: TokenKind::Le,
                line: start_line,
                col: start_col,
            });
            continue;
        }
        if c == '>' && i + 1 < n && chars[i + 1] == '=' {
            i += 2;
            col += 2;
            tokens.push(Token {
                kind: TokenKind::Ge,
                line: start_line,
                col: start_col,
            });
            continue;
        }
        if c == '.' && i + 1 < n && chars[i + 1] == '.' {
            i += 2;
            col += 2;
            tokens.push(Token {
                kind: TokenKind::DotDot,
                line: start_line,
                col: start_col,
            });
            continue;
        }

        // Backslash keywords: \E, \A, \in, \notin, \cap, \cup, or standalone \ (set difference)
        if c == '\\' {
            if i + 1 < n && chars[i + 1].is_ascii_alphabetic() {
                i += 1;
                col += 1;
                let mut word = String::new();
                while i < n && chars[i].is_ascii_alphabetic() {
                    word.push(chars[i]);
                    i += 1;
                    col += 1;
                }
                let kind = match word.as_str() {
                    "E" => TokenKind::Exists,
                    "A" => TokenKind::Forall,
                    "in" => TokenKind::InOp,
                    "notin" => TokenKind::NotInOp,
                    "cap" | "intersect" => TokenKind::Cap,
                    "cup" | "union" => TokenKind::Cup,
                    "subseteq" => TokenKind::SubsetEq,
                    "div" => TokenKind::Div,
                    "times" | "X" => TokenKind::Times,
                    other => {
                        return Err(format!(
                            "Unsupported backslash operator '\\{}' at {}:{}",
                            other, start_line, start_col
                        ))
                    }
                };
                tokens.push(Token {
                    kind,
                    line: start_line,
                    col: start_col,
                });
            } else {
                i += 1;
                col += 1;
                tokens.push(Token {
                    kind: TokenKind::Backslash,
                    line: start_line,
                    col: start_col,
                });
            }
            continue;
        }

        // String literal
        if c == '"' {
            i += 1;
            col += 1;
            let mut s = String::new();
            while i < n && chars[i] != '"' {
                s.push(chars[i]);
                i += 1;
                col += 1;
            }
            if i >= n {
                return Err(format!(
                    "Unterminated string at {}:{}",
                    start_line, start_col
                ));
            }
            i += 1;
            col += 1;
            tokens.push(Token {
                kind: TokenKind::Str(s),
                line: start_line,
                col: start_col,
            });
            continue;
        }

        // Integer literal
        if c.is_ascii_digit() {
            let mut num = String::new();
            while i < n && chars[i].is_ascii_digit() {
                num.push(chars[i]);
                i += 1;
                col += 1;
            }
            let val = num.parse::<u64>().map_err(|e| {
                format!(
                    "Invalid integer '{}' at {}:{}: {}",
                    num, start_line, start_col, e
                )
            })?;
            tokens.push(Token {
                kind: TokenKind::Int(val),
                line: start_line,
                col: start_col,
            });
            continue;
        }

        // Identifier or keyword
        if c.is_ascii_alphabetic() || c == '_' {
            let mut ident = String::new();
            while i < n && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                ident.push(chars[i]);
                i += 1;
                col += 1;
            }
            let kind = match ident.as_str() {
                "MODULE" => TokenKind::Module,
                "EXTENDS" => TokenKind::Extends,
                "CONSTANT" | "CONSTANTS" => TokenKind::Constants,
                "VARIABLE" | "VARIABLES" => TokenKind::Variables,
                "UNCHANGED" => TokenKind::Unchanged,
                "EXCEPT" => TokenKind::Except,
                "IF" => TokenKind::If,
                "THEN" => TokenKind::Then,
                "ELSE" => TokenKind::Else,
                "LET" => TokenKind::Let,
                "IN" => TokenKind::InKw,
                "CASE" => TokenKind::Case,
                "OTHER" => TokenKind::Other,
                "TRUE" => TokenKind::True,
                "FALSE" => TokenKind::False,
                "SUBSET" => TokenKind::Subset,
                "DOMAIN" => TokenKind::Domain,
                "CHOOSE" => TokenKind::Choose,
                "UNION" => TokenKind::BigUnion,
                "ENABLED" => TokenKind::Enabled,
                "ASSUME" | "ASSUMPTION" | "AXIOM" => TokenKind::Assume,
                "THEOREM" | "LEMMA" | "PROPOSITION" | "COROLLARY" => TokenKind::Theorem,
                "INSTANCE" => TokenKind::Instance,
                "LOCAL" => TokenKind::Local,
                _ => TokenKind::Ident(ident),
            };
            tokens.push(Token {
                kind,
                line: start_line,
                col: start_col,
            });
            continue;
        }

        // Single-char tokens
        let kind = match c {
            '=' => TokenKind::Eq,
            '#' => TokenKind::Neq,
            '<' => TokenKind::Lt,
            '>' => TokenKind::Gt,
            '~' => TokenKind::Not,
            '+' => TokenKind::Plus,
            '-' => TokenKind::Minus,
            '*' => TokenKind::Star,
            '%' => TokenKind::Percent,
            '\'' => TokenKind::Prime,
            '!' => TokenKind::Bang,
            '@' => TokenKind::At,
            '.' => TokenKind::Dot,
            ':' => TokenKind::Colon,
            ',' => TokenKind::Comma,
            '(' => TokenKind::LParen,
            ')' => TokenKind::RParen,
            '[' => TokenKind::LBracket,
            ']' => TokenKind::RBracket,
            '{' => TokenKind::LBrace,
            '}' => TokenKind::RBrace,
            other => {
                return Err(format!(
                    "Unexpected character '{}' at {}:{}",
                    other, start_line, start_col
                ))
            }
        };
        i += 1;
        col += 1;
        tokens.push(Token {
            kind,
            line: start_line,
            col: start_col,
        });
    }

    tokens.push(Token {
        kind: TokenKind::Eof,
        line,
        col,
    });
    Ok(tokens)
}
