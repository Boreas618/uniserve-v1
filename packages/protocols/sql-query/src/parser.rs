//! Pure-Rust recursive-descent parser for read-only SQL queries over `stats` and `events`.

/// Parsed read-only SQL statement.
#[derive(Clone, Debug, PartialEq)]
pub enum Statement {
    ShowTables,
    ShowColumns(String),
    Select(SelectStmt),
}

/// `SELECT ... [FROM <table>] [WHERE ...] [GROUP BY ...] [ORDER BY ...] [LIMIT ...]`.
#[derive(Clone, Debug, PartialEq)]
pub struct SelectStmt {
    pub projection: Vec<SelectItem>,
    pub from: Option<String>,
    pub filter: Option<Expr>,
    pub group_by: Vec<Expr>,
    pub order_by: Vec<OrderItem>,
    pub limit: Option<usize>,
}

/// One projected column or wildcard in `SELECT`.
#[derive(Clone, Debug, PartialEq)]
pub enum SelectItem {
    Wildcard,
    Expr { expr: Expr, alias: Option<String> },
}

/// One `ORDER BY` expression and direction.
#[derive(Clone, Debug, PartialEq)]
pub struct OrderItem {
    pub expr: Expr,
    pub desc: bool,
}

/// Scalar or aggregate expression.
#[derive(Clone, Debug, PartialEq)]
pub enum Expr {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    String(String),
    Ident(String),
    MapIndex {
        map: Box<Expr>,
        key: Box<Expr>,
    },
    Unary {
        op: UnaryOp,
        expr: Box<Expr>,
    },
    Binary {
        left: Box<Expr>,
        op: BinaryOp,
        right: Box<Expr>,
    },
    IsNull {
        expr: Box<Expr>,
        negated: bool,
    },
    InList {
        expr: Box<Expr>,
        list: Vec<Expr>,
        negated: bool,
    },
    Cast {
        expr: Box<Expr>,
        target: String,
    },
    Call {
        name: String,
        args: Vec<Expr>,
        wildcard: bool,
    },
    ScalarSubquery(Box<SelectStmt>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnaryOp {
    Not,
    Neg,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinaryOp {
    Or,
    And,
    Eq,
    Neq,
    Lt,
    Le,
    Gt,
    Ge,
    Like,
    Add,
    Sub,
    Mul,
    Div,
}

#[derive(Clone, Debug, PartialEq)]
enum Token {
    Ident(String),
    Int(i64),
    Float(f64),
    String(String),
    Comma,
    Dot,
    LParen,
    RParen,
    LBracket,
    RBracket,
    Star,
    Plus,
    Minus,
    Slash,
    Eq,
    Neq,
    Lt,
    Le,
    Gt,
    Ge,
    Semicolon,
}

/// Hard limit on SQL tokens accepted in a single statement, preventing unbounded allocations in
/// `wasm32` linear memory.
pub const MAX_TOKENS: usize = 4_096;

/// Hard limit on recursive expression and subquery nesting depth, preventing stack overflow traps
/// on the fixed `wasm32` call stack.
pub const MAX_EXPR_DEPTH: usize = 64;

fn tokenize(input: &str) -> Result<Vec<Token>, String> {
    let bytes = input.as_bytes();
    let mut i = 0;
    let mut tokens = Vec::new();
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if b == b'-' && i + 1 < bytes.len() && bytes[i + 1] == b'-' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        match b {
            b',' => {
                tokens.push(Token::Comma);
                i += 1;
            }
            b'.' => {
                tokens.push(Token::Dot);
                i += 1;
            }
            b'(' => {
                tokens.push(Token::LParen);
                i += 1;
            }
            b')' => {
                tokens.push(Token::RParen);
                i += 1;
            }
            b'[' => {
                tokens.push(Token::LBracket);
                i += 1;
            }
            b']' => {
                tokens.push(Token::RBracket);
                i += 1;
            }
            b'*' => {
                tokens.push(Token::Star);
                i += 1;
            }
            b'+' => {
                tokens.push(Token::Plus);
                i += 1;
            }
            b'-' => {
                tokens.push(Token::Minus);
                i += 1;
            }
            b'/' => {
                tokens.push(Token::Slash);
                i += 1;
            }
            b';' => {
                tokens.push(Token::Semicolon);
                i += 1;
            }
            b'=' => {
                tokens.push(Token::Eq);
                i += 1;
            }
            b'!' if i + 1 < bytes.len() && bytes[i + 1] == b'=' => {
                tokens.push(Token::Neq);
                i += 2;
            }
            b'<' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'=' {
                    tokens.push(Token::Le);
                    i += 2;
                } else if i + 1 < bytes.len() && bytes[i + 1] == b'>' {
                    tokens.push(Token::Neq);
                    i += 2;
                } else {
                    tokens.push(Token::Lt);
                    i += 1;
                }
            }
            b'>' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'=' {
                    tokens.push(Token::Ge);
                    i += 2;
                } else {
                    tokens.push(Token::Gt);
                    i += 1;
                }
            }
            b'\'' => {
                i += 1;
                let mut text = String::new();
                let mut closed = false;
                while i < bytes.len() {
                    if bytes[i] == b'\'' {
                        if i + 1 < bytes.len() && bytes[i + 1] == b'\'' {
                            text.push('\'');
                            i += 2;
                        } else {
                            i += 1;
                            closed = true;
                            break;
                        }
                    } else {
                        let ch = input[i..]
                            .chars()
                            .next()
                            .ok_or_else(|| "unterminated string".to_owned())?;
                        text.push(ch);
                        i += ch.len_utf8();
                    }
                }
                if !closed {
                    return Err("unterminated single-quoted string".to_owned());
                }
                tokens.push(Token::String(text));
            }
            b'"' => {
                i += 1;
                let start = i;
                while i < bytes.len() && bytes[i] != b'"' {
                    i += 1;
                }
                if i >= bytes.len() {
                    return Err("unterminated double-quoted identifier".to_owned());
                }
                tokens.push(Token::Ident(input[start..i].to_owned()));
                i += 1;
            }
            b'0'..=b'9' => {
                let start = i;
                let mut is_float = false;
                while i < bytes.len()
                    && (bytes[i].is_ascii_digit() || (bytes[i] == b'.' && !is_float))
                {
                    if bytes[i] == b'.' {
                        is_float = true;
                    }
                    i += 1;
                }
                if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
                    is_float = true;
                    i += 1;
                    if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
                        i += 1;
                    }
                    while i < bytes.len() && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                }
                let raw = &input[start..i];
                if !is_float && let Ok(num) = raw.parse::<i64>() {
                    tokens.push(Token::Int(num));
                } else {
                    let num: f64 = raw
                        .parse()
                        .map_err(|e| format!("invalid numeric literal {raw:?}: {e}"))?;
                    tokens.push(Token::Float(num));
                }
            }
            c if c.is_ascii_alphabetic() || c == b'_' => {
                let start = i;
                while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                tokens.push(Token::Ident(input[start..i].to_owned()));
            }
            other => {
                return Err(format!("unexpected character {:?}", other as char));
            }
        }
        if tokens.len() > MAX_TOKENS {
            return Err(format!(
                "SQL query exceeds maximum token limit ({MAX_TOKENS})"
            ));
        }
    }
    Ok(tokens)
}

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
    depth: usize,
}

impl Parser {
    fn enter<T>(&mut self, f: impl FnOnce(&mut Self) -> Result<T, String>) -> Result<T, String> {
        self.depth += 1;
        if self.depth > MAX_EXPR_DEPTH {
            self.depth -= 1;
            return Err(format!(
                "SQL expression nesting exceeds maximum depth ({MAX_EXPR_DEPTH})"
            ));
        }
        let result = f(self);
        self.depth -= 1;
        result
    }
    fn peek(&self) -> Option<&Token> {
        self.tokens.get(self.pos)
    }

    fn next(&mut self) -> Option<Token> {
        if self.pos < self.tokens.len() {
            let tok = self.tokens[self.pos].clone();
            self.pos += 1;
            Some(tok)
        } else {
            None
        }
    }

    fn peek_kw(&self, kw: &str) -> bool {
        matches!(self.peek(), Some(Token::Ident(ident)) if ident.eq_ignore_ascii_case(kw))
    }

    fn eat_kw(&mut self, kw: &str) -> bool {
        if self.peek_kw(kw) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn expect_kw(&mut self, kw: &str) -> Result<(), String> {
        if self.eat_kw(kw) {
            Ok(())
        } else {
            Err(format!("expected keyword {kw}"))
        }
    }

    fn expect_token(&mut self, expected: &Token) -> Result<(), String> {
        match self.next() {
            Some(tok) if &tok == expected => Ok(()),
            other => Err(format!("expected {expected:?}, found {other:?}")),
        }
    }

    fn parse_statement(&mut self) -> Result<Statement, String> {
        let stmt = if self.eat_kw("SHOW") {
            if self.eat_kw("TABLES") {
                Statement::ShowTables
            } else if self.eat_kw("COLUMNS") {
                self.expect_kw("FROM")?;
                let table = self.expect_ident()?;
                Statement::ShowColumns(table)
            } else {
                return Err(
                    "only SHOW TABLES and SHOW COLUMNS FROM <table> are supported".to_owned(),
                );
            }
        } else if self.peek_kw("SELECT") {
            Statement::Select(self.parse_select()?)
        } else {
            let head = match self.peek() {
                Some(Token::Ident(ident)) => ident.to_ascii_uppercase(),
                _ => "statement".to_owned(),
            };
            return Err(format!(
                "read-only SQL engine refuses `{head}`: only SELECT and SHOW are permitted"
            ));
        };
        while matches!(self.peek(), Some(Token::Semicolon)) {
            self.next();
        }
        if self.peek().is_some() {
            return Err(format!("unexpected trailing token {:?}", self.peek()));
        }
        Ok(stmt)
    }

    fn parse_select(&mut self) -> Result<SelectStmt, String> {
        self.enter(Self::parse_select_inner)
    }

    fn parse_select_inner(&mut self) -> Result<SelectStmt, String> {
        self.expect_kw("SELECT")?;
        let mut projection = Vec::new();
        loop {
            if matches!(self.peek(), Some(Token::Star)) {
                self.next();
                projection.push(SelectItem::Wildcard);
            } else {
                let expr = self.parse_expr()?;
                let alias = if self.eat_kw("AS")
                    || matches!(self.peek(), Some(Token::Ident(id)) if !is_clause_keyword(id))
                {
                    Some(self.expect_ident()?)
                } else {
                    None
                };
                projection.push(SelectItem::Expr { expr, alias });
            }
            if matches!(self.peek(), Some(Token::Comma)) {
                self.next();
            } else {
                break;
            }
        }
        let from = if self.eat_kw("FROM") {
            Some(self.expect_ident()?)
        } else {
            None
        };
        let filter = if self.eat_kw("WHERE") {
            Some(self.parse_expr()?)
        } else {
            None
        };
        let mut group_by = Vec::new();
        if self.eat_kw("GROUP") {
            self.expect_kw("BY")?;
            loop {
                group_by.push(self.parse_expr()?);
                if matches!(self.peek(), Some(Token::Comma)) {
                    self.next();
                } else {
                    break;
                }
            }
        }
        let mut order_by = Vec::new();
        if self.eat_kw("ORDER") {
            self.expect_kw("BY")?;
            loop {
                let expr = self.parse_expr()?;
                let desc = if self.eat_kw("DESC") {
                    true
                } else {
                    let _ = self.eat_kw("ASC");
                    false
                };
                order_by.push(OrderItem { expr, desc });
                if matches!(self.peek(), Some(Token::Comma)) {
                    self.next();
                } else {
                    break;
                }
            }
        }
        let limit = if self.eat_kw("LIMIT") {
            match self.next() {
                Some(Token::Int(n)) if n >= 0 => {
                    Some(usize::try_from(n).map_err(|_| format!("invalid LIMIT value {n}"))?)
                }
                Some(Token::Float(n)) if n >= 0.0 => Some(n as usize),
                other => return Err(format!("invalid LIMIT value {other:?}")),
            }
        } else {
            None
        };
        Ok(SelectStmt {
            projection,
            from,
            filter,
            group_by,
            order_by,
            limit,
        })
    }

    fn expect_ident(&mut self) -> Result<String, String> {
        match self.next() {
            Some(Token::Ident(ident)) => Ok(ident),
            other => Err(format!("expected identifier, found {other:?}")),
        }
    }

    fn parse_expr(&mut self) -> Result<Expr, String> {
        self.enter(Self::parse_or)
    }

    fn parse_or(&mut self) -> Result<Expr, String> {
        let mut left = self.parse_and()?;
        while self.eat_kw("OR") {
            let right = self.parse_and()?;
            left = Expr::Binary {
                left: Box::new(left),
                op: BinaryOp::Or,
                right: Box::new(right),
            };
        }
        Ok(left)
    }

    fn parse_and(&mut self) -> Result<Expr, String> {
        let mut left = self.parse_not()?;
        while self.eat_kw("AND") {
            let right = self.parse_not()?;
            left = Expr::Binary {
                left: Box::new(left),
                op: BinaryOp::And,
                right: Box::new(right),
            };
        }
        Ok(left)
    }

    fn parse_not(&mut self) -> Result<Expr, String> {
        if self.eat_kw("NOT") {
            let expr = self.enter(Self::parse_not)?;
            Ok(Expr::Unary {
                op: UnaryOp::Not,
                expr: Box::new(expr),
            })
        } else {
            self.parse_comparison()
        }
    }

    fn parse_comparison(&mut self) -> Result<Expr, String> {
        let mut left = self.parse_additive()?;
        loop {
            if self.eat_kw("IS") {
                let negated = self.eat_kw("NOT");
                self.expect_kw("NULL")?;
                left = Expr::IsNull {
                    expr: Box::new(left),
                    negated,
                };
                continue;
            }
            if self.eat_kw("NOT") {
                if self.eat_kw("IN") {
                    let list = self.parse_in_list()?;
                    left = Expr::InList {
                        expr: Box::new(left),
                        list,
                        negated: true,
                    };
                    continue;
                }
                return Err("expected IN after NOT".to_owned());
            }
            if self.eat_kw("IN") {
                let list = self.parse_in_list()?;
                left = Expr::InList {
                    expr: Box::new(left),
                    list,
                    negated: false,
                };
                continue;
            }
            if self.eat_kw("LIKE") {
                let right = self.parse_additive()?;
                left = Expr::Binary {
                    left: Box::new(left),
                    op: BinaryOp::Like,
                    right: Box::new(right),
                };
                continue;
            }
            let op = match self.peek() {
                Some(Token::Eq) => Some(BinaryOp::Eq),
                Some(Token::Neq) => Some(BinaryOp::Neq),
                Some(Token::Lt) => Some(BinaryOp::Lt),
                Some(Token::Le) => Some(BinaryOp::Le),
                Some(Token::Gt) => Some(BinaryOp::Gt),
                Some(Token::Ge) => Some(BinaryOp::Ge),
                _ => None,
            };
            if let Some(op) = op {
                self.next();
                let right = self.parse_additive()?;
                left = Expr::Binary {
                    left: Box::new(left),
                    op,
                    right: Box::new(right),
                };
            } else {
                break;
            }
        }
        Ok(left)
    }

    fn parse_in_list(&mut self) -> Result<Vec<Expr>, String> {
        self.expect_token(&Token::LParen)?;
        let mut items = Vec::new();
        if !matches!(self.peek(), Some(Token::RParen)) {
            loop {
                items.push(self.parse_expr()?);
                if matches!(self.peek(), Some(Token::Comma)) {
                    self.next();
                } else {
                    break;
                }
            }
        }
        self.expect_token(&Token::RParen)?;
        Ok(items)
    }

    fn parse_additive(&mut self) -> Result<Expr, String> {
        let mut left = self.parse_multiplicative()?;
        loop {
            let op = match self.peek() {
                Some(Token::Plus) => Some(BinaryOp::Add),
                Some(Token::Minus) => Some(BinaryOp::Sub),
                _ => None,
            };
            if let Some(op) = op {
                self.next();
                let right = self.parse_multiplicative()?;
                left = Expr::Binary {
                    left: Box::new(left),
                    op,
                    right: Box::new(right),
                };
            } else {
                break;
            }
        }
        Ok(left)
    }

    fn parse_multiplicative(&mut self) -> Result<Expr, String> {
        let mut left = self.parse_unary()?;
        loop {
            let op = match self.peek() {
                Some(Token::Star) => Some(BinaryOp::Mul),
                Some(Token::Slash) => Some(BinaryOp::Div),
                _ => None,
            };
            if let Some(op) = op {
                self.next();
                let right = self.parse_unary()?;
                left = Expr::Binary {
                    left: Box::new(left),
                    op,
                    right: Box::new(right),
                };
            } else {
                break;
            }
        }
        Ok(left)
    }

    fn parse_unary(&mut self) -> Result<Expr, String> {
        if matches!(self.peek(), Some(Token::Minus)) {
            self.next();
            let expr = self.enter(Self::parse_unary)?;
            return Ok(Expr::Unary {
                op: UnaryOp::Neg,
                expr: Box::new(expr),
            });
        }
        self.parse_postfix()
    }

    fn parse_postfix(&mut self) -> Result<Expr, String> {
        let mut expr = self.parse_primary()?;
        while matches!(self.peek(), Some(Token::LBracket)) {
            self.next();
            let key = self.parse_expr()?;
            self.expect_token(&Token::RBracket)?;
            expr = Expr::MapIndex {
                map: Box::new(expr),
                key: Box::new(key),
            };
        }
        Ok(expr)
    }

    fn parse_primary(&mut self) -> Result<Expr, String> {
        match self.next() {
            Some(Token::Int(n)) => Ok(Expr::Int(n)),
            Some(Token::Float(n)) => Ok(Expr::Float(n)),
            Some(Token::String(s)) => Ok(Expr::String(s)),
            Some(Token::LParen) => {
                if self.peek_kw("SELECT") {
                    let sub = self.parse_select()?;
                    self.expect_token(&Token::RParen)?;
                    Ok(Expr::ScalarSubquery(Box::new(sub)))
                } else {
                    let expr = self.parse_expr()?;
                    self.expect_token(&Token::RParen)?;
                    Ok(expr)
                }
            }
            Some(Token::Ident(ident)) => {
                if ident.eq_ignore_ascii_case("NULL") {
                    return Ok(Expr::Null);
                }
                if ident.eq_ignore_ascii_case("TRUE") {
                    return Ok(Expr::Bool(true));
                }
                if ident.eq_ignore_ascii_case("FALSE") {
                    return Ok(Expr::Bool(false));
                }
                if ident.eq_ignore_ascii_case("CAST") && matches!(self.peek(), Some(Token::LParen))
                {
                    self.next();
                    let expr = self.parse_expr()?;
                    self.expect_kw("AS")?;
                    let target = self.expect_ident()?;
                    self.expect_token(&Token::RParen)?;
                    return Ok(Expr::Cast {
                        expr: Box::new(expr),
                        target: target.to_ascii_uppercase(),
                    });
                }
                if matches!(self.peek(), Some(Token::LParen)) {
                    self.next();
                    let mut args = Vec::new();
                    let mut wildcard = false;
                    if matches!(self.peek(), Some(Token::Star)) {
                        self.next();
                        wildcard = true;
                    } else if !matches!(self.peek(), Some(Token::RParen)) {
                        loop {
                            args.push(self.parse_expr()?);
                            if matches!(self.peek(), Some(Token::Comma)) {
                                self.next();
                            } else {
                                break;
                            }
                        }
                    }
                    self.expect_token(&Token::RParen)?;
                    return Ok(Expr::Call {
                        name: ident.to_ascii_uppercase(),
                        args,
                        wildcard,
                    });
                }
                // Support qualified `table.column` by taking the column name.
                if matches!(self.peek(), Some(Token::Dot)) {
                    self.next();
                    let col = self.expect_ident()?;
                    return Ok(Expr::Ident(col));
                }
                Ok(Expr::Ident(ident))
            }
            other => Err(format!("unexpected token {other:?} in expression")),
        }
    }
}

fn is_clause_keyword(ident: &str) -> bool {
    matches!(
        ident.to_ascii_uppercase().as_str(),
        "FROM" | "WHERE" | "GROUP" | "ORDER" | "LIMIT" | "ASC" | "DESC" | "AND" | "OR"
    )
}

/// Parses a read-only SQL query string.
pub fn parse(sql: &str) -> Result<Statement, String> {
    let tokens = tokenize(sql)?;
    if tokens.is_empty() {
        return Err("empty SQL query".to_owned());
    }
    let mut parser = Parser {
        tokens,
        pos: 0,
        depth: 0,
    };
    parser.parse_statement()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_excessive_parenthesis_and_unary_nesting_without_stack_overflow() {
        let parens = format!("SELECT {}1{}", "(".repeat(200), ")".repeat(200));
        let err = parse(&parens).unwrap_err();
        assert!(err.contains("maximum depth"), "unexpected error: {err}");

        let nots = format!("SELECT {}TRUE", "NOT ".repeat(200));
        let err = parse(&nots).unwrap_err();
        assert!(err.contains("maximum depth"), "unexpected error: {err}");

        let negs = format!("SELECT {}1", "- ".repeat(200));
        let err = parse(&negs).unwrap_err();
        assert!(err.contains("maximum depth"), "unexpected error: {err}");
    }

    #[test]
    fn rejects_excessive_token_count() {
        let many = format!("SELECT {}", vec!["1"; MAX_TOKENS + 10].join(" + "));
        let err = parse(&many).unwrap_err();
        assert!(err.contains("token limit"), "unexpected error: {err}");
    }
}
