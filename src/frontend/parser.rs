use std::collections::BTreeMap;

use crate::frontend::ast::{
    BinOp, ConfigAst, ConstValue, ExceptStep, Expr, InstanceDecl, ModuleAst, OpDef, UnOp,
};
use crate::frontend::lexer::{tokenize, tokenize_module, Token, TokenKind};

enum TopLevelItem {
    Def(OpDef),
    Instance(InstanceDecl),
}

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
}

impl Parser {
    fn new(tokens: Vec<Token>) -> Self {
        Self { tokens, pos: 0 }
    }

    fn peek(&self) -> &Token {
        &self.tokens[self.pos]
    }

    fn peek_kind(&self) -> &TokenKind {
        &self.tokens[self.pos].kind
    }

    fn peek_at(&self, offset: usize) -> &TokenKind {
        let idx = (self.pos + offset).min(self.tokens.len() - 1);
        &self.tokens[idx].kind
    }

    fn bump(&mut self) -> Token {
        let tok = self.tokens[self.pos].clone();
        if self.pos + 1 < self.tokens.len() {
            self.pos += 1;
        }
        tok
    }

    fn expect(&mut self, expected: TokenKind) -> Result<Token, String> {
        let tok = self.peek().clone();
        if tok.kind == expected {
            self.bump();
            Ok(tok)
        } else {
            Err(format!(
                "Expected {:?}, found {:?} at {}:{}",
                expected, tok.kind, tok.line, tok.col
            ))
        }
    }

    fn expect_cfg_ident(&mut self) -> Result<String, String> {
        let mut name = self.expect_ident()?;
        while *self.peek_kind() == TokenKind::Bang {
            self.bump();
            let rhs = self.expect_ident()?;
            name.push('!');
            name.push_str(&rhs);
        }
        Ok(name)
    }

    fn expect_ident(&mut self) -> Result<String, String> {
        let tok = self.peek().clone();
        match tok.kind {
            TokenKind::Ident(s) => {
                self.bump();
                Ok(s)
            }
            other => Err(format!(
                "Expected identifier, found {:?} at {}:{}",
                other, tok.line, tok.col
            )),
        }
    }

    fn parse_ident_list(&mut self) -> Result<Vec<String>, String> {
        let mut items = vec![self.expect_ident()?];
        while *self.peek_kind() == TokenKind::Comma {
            self.bump();
            items.push(self.expect_ident()?);
        }
        Ok(items)
    }

    fn parse_module(&mut self) -> Result<ModuleAst, String> {
        self.expect(TokenKind::ModuleHeader)?;
        self.expect(TokenKind::Module)?;
        let name = self.expect_ident()?;
        self.expect(TokenKind::ModuleHeader)?;

        let mut extends = Vec::new();
        let mut constants = Vec::new();
        let mut variables = Vec::new();
        let mut instances = Vec::new();
        let mut defs = Vec::new();

        while *self.peek_kind() != TokenKind::ModuleEnd && *self.peek_kind() != TokenKind::Eof {
            match self.peek_kind() {
                TokenKind::ModuleHeader | TokenKind::Local => {
                    self.bump();
                }
                TokenKind::Extends => {
                    self.bump();
                    extends.extend(self.parse_ident_list()?);
                }
                TokenKind::Constants => {
                    self.bump();
                    constants.extend(self.parse_const_decl_list()?);
                }
                TokenKind::Variables => {
                    self.bump();
                    variables.extend(self.parse_ident_list()?);
                }
                TokenKind::Recursive => {
                    self.bump();
                    let _ = self.parse_const_decl_list()?;
                }
                TokenKind::Assume | TokenKind::Theorem => {
                    self.skip_non_def_top_level();
                }
                TokenKind::Instance => {
                    instances.push(self.parse_instance_decl(None, Vec::new())?);
                }
                TokenKind::Ident(_) => match self.parse_op_def_or_instance()? {
                    TopLevelItem::Def(def) => defs.push(def),
                    TopLevelItem::Instance(inst) => instances.push(inst),
                },
                other => {
                    let t = self.peek();
                    return Err(format!(
                        "Unexpected top-level token {:?} at {}:{}",
                        other, t.line, t.col
                    ));
                }
            }
        }

        if *self.peek_kind() == TokenKind::ModuleEnd {
            self.bump();
        }

        Ok(ModuleAst {
            name,
            extends,
            constants,
            variables,
            instances,
            defs,
        })
    }

    fn is_top_level_start(&self) -> bool {
        let tok = self.peek();
        match &tok.kind {
            TokenKind::ModuleEnd
            | TokenKind::ModuleHeader
            | TokenKind::Eof
            | TokenKind::Extends
            | TokenKind::Constants
            | TokenKind::Variables
            | TokenKind::Assume
            | TokenKind::Theorem
            | TokenKind::Instance
            | TokenKind::Local
            | TokenKind::Recursive => true,
            TokenKind::Ident(_) if tok.col == 1 => {
                // Top-level operator definition: `Name ==`, `Name(...) ==`, `Name[...] ==`, or `a \op b ==`
                if *self.peek_at(1) == TokenKind::DefEq {
                    return true;
                }
                if matches!(self.peek_at(1), TokenKind::UserInfix(_))
                    && matches!(self.peek_at(2), TokenKind::Ident(_))
                    && *self.peek_at(3) == TokenKind::DefEq
                {
                    return true;
                }
                if *self.peek_at(1) == TokenKind::LParen {
                    let mut off = 2;
                    while off < 32 {
                        match self.peek_at(off) {
                            TokenKind::RParen => return *self.peek_at(off + 1) == TokenKind::DefEq,
                            TokenKind::Eof => return false,
                            _ => off += 1,
                        }
                    }
                }
                if *self.peek_at(1) == TokenKind::LBracket {
                    let mut off = 2;
                    let mut depth = 1usize;
                    while off < 64 {
                        match self.peek_at(off) {
                            TokenKind::LBracket => {
                                depth += 1;
                                off += 1;
                            }
                            TokenKind::RBracket => {
                                depth -= 1;
                                if depth == 0 {
                                    return *self.peek_at(off + 1) == TokenKind::DefEq;
                                }
                                off += 1;
                            }
                            TokenKind::Eof => return false,
                            _ => off += 1,
                        }
                    }
                }
                false
            }
            _ => false,
        }
    }

    fn skip_non_def_top_level(&mut self) {
        self.bump();
        while !self.is_top_level_start() {
            self.bump();
        }
    }

    fn parse_instance_decl(
        &mut self,
        alias: Option<String>,
        params: Vec<String>,
    ) -> Result<InstanceDecl, String> {
        self.expect(TokenKind::Instance)?;
        let module = self.expect_ident()?;
        let mut substitutions = Vec::new();
        if matches!(self.peek_kind(), TokenKind::Ident(w) if w == "WITH") {
            self.bump();
            loop {
                let target = self.expect_ident()?;
                self.expect(TokenKind::LArrow)?;
                let expr = self.parse_expr(0)?;
                substitutions.push((target, expr));
                if *self.peek_kind() == TokenKind::Comma {
                    self.bump();
                } else {
                    break;
                }
            }
        }
        Ok(InstanceDecl {
            alias,
            params,
            module,
            substitutions,
        })
    }

    fn parse_const_decl_list(&mut self) -> Result<Vec<String>, String> {
        let mut list = Vec::new();
        loop {
            let name = self.expect_ident()?;
            // Optional higher-order operator arity placeholder: `Op(_, _)`
            if *self.peek_kind() == TokenKind::LParen {
                self.bump();
                let mut depth = 1usize;
                while depth > 0 && *self.peek_kind() != TokenKind::Eof {
                    match self.peek_kind() {
                        TokenKind::LParen => {
                            depth += 1;
                            self.bump();
                        }
                        TokenKind::RParen => {
                            depth -= 1;
                            self.bump();
                        }
                        _ => {
                            self.bump();
                        }
                    }
                }
            }
            list.push(name);
            if *self.peek_kind() == TokenKind::Comma {
                self.bump();
            } else {
                break;
            }
        }
        Ok(list)
    }

    fn parse_func_binders(&mut self) -> Result<Vec<(String, Expr)>, String> {
        let mut binders = Vec::new();
        loop {
            if *self.peek_kind() == TokenKind::LAngle {
                self.bump();
                let tvars = self.parse_ident_list()?;
                self.expect(TokenKind::RAngle)?;
                self.expect(TokenKind::InOp)?;
                let domain = self.parse_expr(0)?;
                if let Expr::Cartesian(parts) = domain {
                    if parts.len() == tvars.len() {
                        for (v, d) in tvars.into_iter().zip(parts) {
                            binders.push((v, d));
                        }
                    } else {
                        for v in tvars {
                            binders.push((v, Expr::Cartesian(parts.clone())));
                        }
                    }
                } else {
                    for v in tvars {
                        binders.push((v, domain.clone()));
                    }
                }
            } else {
                let mut vars = vec![self.expect_ident()?];
                while *self.peek_kind() == TokenKind::Comma {
                    self.bump();
                    vars.push(self.expect_ident()?);
                }
                self.expect(TokenKind::InOp)?;
                let domain = self.parse_expr(0)?;
                for v in vars {
                    binders.push((v, domain.clone()));
                }
            }
            if *self.peek_kind() == TokenKind::Comma {
                self.bump();
            } else {
                break;
            }
        }
        Ok(binders)
    }

    fn parse_op_def_or_instance(&mut self) -> Result<TopLevelItem, String> {
        let save = self.pos;
        if matches!(self.peek_kind(), TokenKind::Ident(_))
            && matches!(
                self.peek_at(1),
                TokenKind::UserInfix(_) | TokenKind::LBracket
            )
        {
            return self.parse_op_def().map(TopLevelItem::Def);
        }
        let name = self.expect_ident()?;
        let mut params = Vec::new();
        if *self.peek_kind() == TokenKind::LParen {
            self.bump();
            if *self.peek_kind() != TokenKind::RParen {
                params = self.parse_op_param_list()?;
            }
            self.expect(TokenKind::RParen)?;
        }
        self.expect(TokenKind::DefEq)?;
        if *self.peek_kind() == TokenKind::Instance {
            let inst = self.parse_instance_decl(Some(name), params)?;
            return Ok(TopLevelItem::Instance(inst));
        }
        self.pos = save;
        self.parse_op_def().map(TopLevelItem::Def)
    }

    fn parse_op_param_list(&mut self) -> Result<Vec<String>, String> {
        let mut params = Vec::new();
        loop {
            let p = self.expect_ident()?;
            // Higher-order operator parameter arity annotation: `P(_)` or `Op(_, _)`
            if *self.peek_kind() == TokenKind::LParen {
                self.bump();
                let mut depth = 1usize;
                while depth > 0 && *self.peek_kind() != TokenKind::Eof {
                    match self.peek_kind() {
                        TokenKind::LParen => {
                            depth += 1;
                            self.bump();
                        }
                        TokenKind::RParen => {
                            depth -= 1;
                            self.bump();
                        }
                        _ => {
                            self.bump();
                        }
                    }
                }
            }
            params.push(p);
            if *self.peek_kind() == TokenKind::Comma {
                self.bump();
            } else {
                break;
            }
        }
        Ok(params)
    }

    fn parse_op_def(&mut self) -> Result<OpDef, String> {
        let name = self.expect_ident()?;
        // User-defined infix operator: `a \prec b == body`
        if let TokenKind::UserInfix(op_name) = self.peek_kind().clone() {
            self.bump();
            let rhs_param = self.expect_ident()?;
            self.expect(TokenKind::DefEq)?;
            let body = self.parse_expr(0)?;
            return Ok(OpDef {
                name: op_name,
                params: vec![name, rhs_param],
                body,
            });
        }
        // Function-definition syntax: `f[x \in S] == body` or `f[x, y \in S] == body`
        if *self.peek_kind() == TokenKind::LBracket {
            self.bump();
            let binders = self.parse_func_binders()?;
            self.expect(TokenKind::RBracket)?;
            self.expect(TokenKind::DefEq)?;
            let mut body = self.parse_expr(0)?;
            for (var, domain) in binders.into_iter().rev() {
                body = Expr::FuncConstruct {
                    var,
                    domain: Box::new(domain),
                    body: Box::new(body),
                };
            }
            return Ok(OpDef {
                name,
                params: Vec::new(),
                body,
            });
        }
        let mut params = Vec::new();
        if *self.peek_kind() == TokenKind::LParen {
            self.bump();
            if *self.peek_kind() != TokenKind::RParen {
                params = self.parse_op_param_list()?;
            }
            self.expect(TokenKind::RParen)?;
        }
        self.expect(TokenKind::DefEq)?;
        let body = self.parse_expr(0)?;
        Ok(OpDef { name, params, body })
    }

    fn parse_expr(&mut self, min_col: usize) -> Result<Expr, String> {
        // Bulleted /\ or \/ lists using column indentation.
        match self.peek_kind() {
            TokenKind::And => {
                let bullet_col = self.peek().col;
                if bullet_col < min_col {
                    return Err(format!(
                        "Unexpected indentation for '/\\' at {}:{}",
                        self.peek().line,
                        bullet_col
                    ));
                }
                self.bump();
                let mut acc = self.parse_expr(bullet_col + 1)?;
                while *self.peek_kind() == TokenKind::And && self.peek().col == bullet_col {
                    self.bump();
                    let rhs = self.parse_expr(bullet_col + 1)?;
                    acc = Expr::Binary {
                        op: BinOp::And,
                        lhs: Box::new(acc),
                        rhs: Box::new(rhs),
                    };
                }
                return self.parse_bullet_tail(acc, min_col);
            }
            TokenKind::Or => {
                let bullet_col = self.peek().col;
                if bullet_col < min_col {
                    return Err(format!(
                        "Unexpected indentation for '\\/' at {}:{}",
                        self.peek().line,
                        bullet_col
                    ));
                }
                self.bump();
                let mut acc = self.parse_expr(bullet_col + 1)?;
                while *self.peek_kind() == TokenKind::Or && self.peek().col == bullet_col {
                    self.bump();
                    let rhs = self.parse_expr(bullet_col + 1)?;
                    acc = Expr::Binary {
                        op: BinOp::Or,
                        lhs: Box::new(acc),
                        rhs: Box::new(rhs),
                    };
                }
                return self.parse_bullet_tail(acc, min_col);
            }
            _ => {}
        }

        self.parse_control_or_quantifier(min_col)
    }

    fn parse_bullet_tail(&mut self, mut lhs: Expr, min_col: usize) -> Result<Expr, String> {
        loop {
            let op = match self.peek_kind() {
                TokenKind::Implies => Some(BinOp::Implies),
                TokenKind::Iff => Some(BinOp::Iff),
                _ => None,
            };
            if let Some(op) = op {
                if self.peek().col >= min_col {
                    self.bump();
                    let rhs = self.parse_expr(min_col)?;
                    lhs = Expr::Binary {
                        op,
                        lhs: Box::new(lhs),
                        rhs: Box::new(rhs),
                    };
                    continue;
                }
            }
            break;
        }
        while *self.peek_kind() == TokenKind::LeadsTo && self.peek().col >= min_col {
            self.bump();
            let rhs = self.parse_implies(min_col)?;
            lhs = Expr::Binary {
                op: BinOp::LeadsTo,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_control_or_quantifier(&mut self, min_col: usize) -> Result<Expr, String> {
        match self.peek_kind() {
            TokenKind::Exists | TokenKind::Forall => {
                let is_exists = *self.peek_kind() == TokenKind::Exists;
                self.bump();
                let mut binders: Vec<(String, Expr)> = Vec::new();
                let mut tuple_lets: Vec<OpDef> = Vec::new();
                let mut tup_counter = 0usize;
                loop {
                    if *self.peek_kind() == TokenKind::LAngle {
                        self.bump();
                        let tvars = self.parse_ident_list()?;
                        self.expect(TokenKind::RAngle)?;
                        self.expect(TokenKind::InOp)?;
                        let domain = self.parse_expr(min_col)?;
                        if let Expr::Cartesian(parts) = domain {
                            if parts.len() == tvars.len() {
                                for (v, d) in tvars.into_iter().zip(parts) {
                                    binders.push((v, d));
                                }
                            } else {
                                let tname = format!("__tup{}", tup_counter);
                                tup_counter += 1;
                                for (idx, v) in tvars.into_iter().enumerate() {
                                    tuple_lets.push(OpDef {
                                        name: v,
                                        params: Vec::new(),
                                        body: Expr::FuncApp {
                                            func: Box::new(Expr::Ident(tname.clone())),
                                            arg: Box::new(Expr::Int((idx + 1) as u64)),
                                        },
                                    });
                                }
                                binders.push((tname, Expr::Cartesian(parts)));
                            }
                        } else {
                            let tname = format!("__tup{}", tup_counter);
                            tup_counter += 1;
                            for (idx, v) in tvars.into_iter().enumerate() {
                                tuple_lets.push(OpDef {
                                    name: v,
                                    params: Vec::new(),
                                    body: Expr::FuncApp {
                                        func: Box::new(Expr::Ident(tname.clone())),
                                        arg: Box::new(Expr::Int((idx + 1) as u64)),
                                    },
                                });
                            }
                            binders.push((tname, domain));
                        }
                    } else {
                        let mut vars = vec![self.expect_ident()?];
                        while *self.peek_kind() == TokenKind::Comma {
                            self.bump();
                            vars.push(self.expect_ident()?);
                        }
                        self.expect(TokenKind::InOp)?;
                        let domain = self.parse_expr(min_col)?;
                        for v in vars {
                            binders.push((v, domain.clone()));
                        }
                    }
                    if *self.peek_kind() == TokenKind::Comma {
                        self.bump();
                    } else {
                        break;
                    }
                }
                self.expect(TokenKind::Colon)?;
                let mut body = self.parse_expr(min_col)?;
                if !tuple_lets.is_empty() {
                    body = Expr::Let {
                        defs: tuple_lets,
                        body: Box::new(body),
                    };
                }
                for (var, domain) in binders.into_iter().rev() {
                    body = if is_exists {
                        Expr::Exists {
                            var,
                            domain: Box::new(domain),
                            body: Box::new(body),
                        }
                    } else {
                        Expr::Forall {
                            var,
                            domain: Box::new(domain),
                            body: Box::new(body),
                        }
                    };
                }
                Ok(body)
            }
            TokenKind::Choose => {
                self.bump();
                let (var, tuple_lets) = if *self.peek_kind() == TokenKind::LAngle {
                    self.bump();
                    let tvars = self.parse_ident_list()?;
                    self.expect(TokenKind::RAngle)?;
                    let tname = "__choose_tup".to_string();
                    let lets: Vec<OpDef> = tvars
                        .into_iter()
                        .enumerate()
                        .map(|(idx, v)| OpDef {
                            name: v,
                            params: Vec::new(),
                            body: Expr::FuncApp {
                                func: Box::new(Expr::Ident(tname.clone())),
                                arg: Box::new(Expr::Int((idx + 1) as u64)),
                            },
                        })
                        .collect();
                    (tname, lets)
                } else {
                    (self.expect_ident()?, Vec::new())
                };
                let domain = if *self.peek_kind() == TokenKind::InOp {
                    self.bump();
                    self.parse_expr(min_col)?
                } else {
                    Expr::Ident("__UNBOUNDED__".to_string())
                };
                self.expect(TokenKind::Colon)?;
                let mut body = self.parse_expr(min_col)?;
                if !tuple_lets.is_empty() {
                    body = Expr::Let {
                        defs: tuple_lets,
                        body: Box::new(body),
                    };
                }
                Ok(Expr::Choose {
                    var,
                    domain: Box::new(domain),
                    body: Box::new(body),
                })
            }
            TokenKind::Let => {
                self.bump();
                let mut defs = Vec::new();
                while *self.peek_kind() != TokenKind::InKw && *self.peek_kind() != TokenKind::Eof {
                    if *self.peek_kind() == TokenKind::Recursive {
                        self.bump();
                        let _ = self.parse_const_decl_list()?;
                        continue;
                    }
                    defs.push(self.parse_op_def()?);
                }
                self.expect(TokenKind::InKw)?;
                let body = self.parse_expr(min_col)?;
                Ok(Expr::Let {
                    defs,
                    body: Box::new(body),
                })
            }
            TokenKind::Case => {
                self.bump();
                let mut arms = Vec::new();
                let mut other = None;
                loop {
                    if *self.peek_kind() == TokenKind::Other {
                        self.bump();
                        self.expect(TokenKind::Arrow)?;
                        other = Some(Box::new(self.parse_expr(min_col)?));
                    } else {
                        let cond = self.parse_expr(min_col)?;
                        self.expect(TokenKind::Arrow)?;
                        let val = self.parse_expr(min_col)?;
                        arms.push((cond, val));
                    }
                    if *self.peek_kind() == TokenKind::Box && self.peek().col >= min_col {
                        self.bump();
                    } else {
                        break;
                    }
                }
                Ok(Expr::Case { arms, other })
            }
            TokenKind::Lambda => {
                self.bump();
                let params = self.parse_ident_list()?;
                self.expect(TokenKind::Colon)?;
                let body = self.parse_expr(min_col)?;
                Ok(Expr::Lambda {
                    params,
                    body: Box::new(body),
                })
            }
            TokenKind::If => {
                self.bump();
                let cond = self.parse_expr(min_col)?;
                self.expect(TokenKind::Then)?;
                let then_br = self.parse_expr(min_col)?;
                self.expect(TokenKind::Else)?;
                let else_br = self.parse_expr(min_col)?;
                Ok(Expr::If {
                    cond: Box::new(cond),
                    then_br: Box::new(then_br),
                    else_br: Box::new(else_br),
                })
            }
            _ => self.parse_leads_to(min_col),
        }
    }

    fn parse_leads_to(&mut self, min_col: usize) -> Result<Expr, String> {
        let mut lhs = self.parse_implies(min_col)?;
        while *self.peek_kind() == TokenKind::LeadsTo && self.peek().col >= min_col {
            self.bump();
            let rhs = self.parse_implies(min_col)?;
            lhs = Expr::Binary {
                op: BinOp::LeadsTo,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_implies(&mut self, min_col: usize) -> Result<Expr, String> {
        let mut lhs = self.parse_or(min_col)?;
        loop {
            let op = match self.peek_kind() {
                TokenKind::Implies => Some(BinOp::Implies),
                TokenKind::Iff => Some(BinOp::Iff),
                _ => None,
            };
            if let Some(op) = op {
                if self.peek().col >= min_col {
                    self.bump();
                    let rhs = self.parse_expr(min_col)?;
                    lhs = Expr::Binary {
                        op,
                        lhs: Box::new(lhs),
                        rhs: Box::new(rhs),
                    };
                    continue;
                }
            }
            break;
        }
        Ok(lhs)
    }

    fn parse_or(&mut self, min_col: usize) -> Result<Expr, String> {
        let mut lhs = self.parse_and(min_col)?;
        while *self.peek_kind() == TokenKind::Or && self.peek().col >= min_col {
            self.bump();
            let rhs = self.parse_and(min_col)?;
            lhs = Expr::Binary {
                op: BinOp::Or,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_and(&mut self, min_col: usize) -> Result<Expr, String> {
        let mut lhs = self.parse_comparison(min_col)?;
        while *self.peek_kind() == TokenKind::And && self.peek().col >= min_col {
            self.bump();
            let rhs = self.parse_comparison(min_col)?;
            lhs = Expr::Binary {
                op: BinOp::And,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_comparison(&mut self, min_col: usize) -> Result<Expr, String> {
        let lhs = self.parse_set_op(min_col)?;
        let op = match self.peek_kind() {
            TokenKind::Eq => Some(BinOp::Eq),
            TokenKind::Neq => Some(BinOp::Neq),
            TokenKind::Lt => Some(BinOp::Lt),
            TokenKind::Le => Some(BinOp::Le),
            TokenKind::Gt => Some(BinOp::Gt),
            TokenKind::Ge => Some(BinOp::Ge),
            TokenKind::InOp => Some(BinOp::In),
            TokenKind::NotInOp => Some(BinOp::NotIn),
            TokenKind::SubsetEq => Some(BinOp::SubsetEq),
            _ => None,
        };
        if let Some(op) = op {
            if self.peek().col >= min_col {
                self.bump();
                let rhs = self.parse_set_op(min_col)?;
                return Ok(Expr::Binary {
                    op,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                });
            }
        } else if let TokenKind::UserInfix(op_name) = self.peek_kind().clone() {
            if self.peek().col >= min_col {
                self.bump();
                let rhs = self.parse_set_op(min_col)?;
                return Ok(Expr::Call {
                    name: op_name,
                    args: vec![lhs, rhs],
                });
            }
        }
        Ok(lhs)
    }

    fn parse_set_op(&mut self, min_col: usize) -> Result<Expr, String> {
        let mut lhs = self.parse_cartesian(min_col)?;
        loop {
            let op = match self.peek_kind() {
                TokenKind::Backslash => Some(BinOp::SetMinus),
                TokenKind::Cap => Some(BinOp::SetCap),
                TokenKind::Cup => Some(BinOp::SetCup),
                TokenKind::AtAt => Some(BinOp::AtAt),
                TokenKind::ColonGt => Some(BinOp::ColonGt),
                _ => None,
            };
            if let Some(op) = op {
                if self.peek().col >= min_col {
                    self.bump();
                    let rhs = self.parse_cartesian(min_col)?;
                    lhs = Expr::Binary {
                        op,
                        lhs: Box::new(lhs),
                        rhs: Box::new(rhs),
                    };
                    continue;
                }
            }
            break;
        }
        Ok(lhs)
    }

    fn parse_cartesian(&mut self, min_col: usize) -> Result<Expr, String> {
        let first = self.parse_range(min_col)?;
        if *self.peek_kind() == TokenKind::Times && self.peek().col >= min_col {
            let mut parts = vec![first];
            while *self.peek_kind() == TokenKind::Times && self.peek().col >= min_col {
                self.bump();
                parts.push(self.parse_range(min_col)?);
            }
            return Ok(Expr::Cartesian(parts));
        }
        Ok(first)
    }

    fn parse_range(&mut self, min_col: usize) -> Result<Expr, String> {
        let lhs = self.parse_additive(min_col)?;
        if *self.peek_kind() == TokenKind::DotDot && self.peek().col >= min_col {
            self.bump();
            let rhs = self.parse_additive(min_col)?;
            return Ok(Expr::Range {
                lo: Box::new(lhs),
                hi: Box::new(rhs),
            });
        }
        Ok(lhs)
    }

    fn parse_additive(&mut self, min_col: usize) -> Result<Expr, String> {
        let mut lhs = self.parse_multiplicative(min_col)?;
        loop {
            let op = match self.peek_kind() {
                TokenKind::Plus => Some(BinOp::Add),
                TokenKind::Minus => Some(BinOp::Sub),
                TokenKind::SeqConcat => Some(BinOp::SeqConcat),
                _ => None,
            };
            if let Some(op) = op {
                if self.peek().col >= min_col {
                    self.bump();
                    let rhs = self.parse_multiplicative(min_col)?;
                    lhs = Expr::Binary {
                        op,
                        lhs: Box::new(lhs),
                        rhs: Box::new(rhs),
                    };
                    continue;
                }
            }
            break;
        }
        Ok(lhs)
    }

    fn parse_multiplicative(&mut self, min_col: usize) -> Result<Expr, String> {
        let mut lhs = self.parse_unary(min_col)?;
        loop {
            let op = match self.peek_kind() {
                TokenKind::Star => Some(BinOp::Mul),
                TokenKind::Div => Some(BinOp::Div),
                TokenKind::Percent => Some(BinOp::Mod),
                TokenKind::Caret => Some(BinOp::Pow),
                _ => None,
            };
            if let Some(op) = op {
                if self.peek().col >= min_col {
                    self.bump();
                    let rhs = self.parse_unary(min_col)?;
                    lhs = Expr::Binary {
                        op,
                        lhs: Box::new(lhs),
                        rhs: Box::new(rhs),
                    };
                    continue;
                }
            }
            break;
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self, min_col: usize) -> Result<Expr, String> {
        if *self.peek_kind() == TokenKind::Not {
            self.bump();
            let expr = if matches!(self.peek_kind(), TokenKind::And | TokenKind::Or) {
                let bcol = self.peek().col;
                self.parse_expr(bcol)?
            } else {
                self.parse_unary(min_col)?
            };
            return Ok(Expr::Unary {
                op: UnOp::Not,
                expr: Box::new(expr),
            });
        }
        if *self.peek_kind() == TokenKind::Minus {
            self.bump();
            let expr = self.parse_unary(min_col)?;
            return Ok(Expr::Unary {
                op: UnOp::Neg,
                expr: Box::new(expr),
            });
        }
        if *self.peek_kind() == TokenKind::Subset {
            self.bump();
            let expr = self.parse_unary(min_col)?;
            return Ok(Expr::Subset(Box::new(expr)));
        }
        if *self.peek_kind() == TokenKind::Domain {
            self.bump();
            let expr = self.parse_unary(min_col)?;
            return Ok(Expr::Domain(Box::new(expr)));
        }
        if *self.peek_kind() == TokenKind::BigUnion {
            self.bump();
            let expr = self.parse_unary(min_col)?;
            return Ok(Expr::BigUnion(Box::new(expr)));
        }
        if *self.peek_kind() == TokenKind::Enabled {
            self.bump();
            let expr = self.parse_unary(min_col)?;
            return Ok(Expr::Enabled(Box::new(expr)));
        }
        if *self.peek_kind() == TokenKind::Diamond {
            self.bump();
            let expr = if matches!(self.peek_kind(), TokenKind::And | TokenKind::Or) {
                let bcol = self.peek().col;
                self.parse_expr(bcol)?
            } else {
                self.parse_unary(min_col)?
            };
            return Ok(Expr::Eventually(Box::new(expr)));
        }
        if *self.peek_kind() == TokenKind::Box {
            self.bump();
            if *self.peek_kind() == TokenKind::Diamond {
                self.bump();
                let expr = if matches!(self.peek_kind(), TokenKind::And | TokenKind::Or) {
                    let bcol = self.peek().col;
                    self.parse_expr(bcol)?
                } else {
                    self.parse_unary(min_col)?
                };
                return Ok(Expr::AlwaysEventually(Box::new(expr)));
            }
            if *self.peek_kind() == TokenKind::LBracket {
                // [][P]_vars or [][P]_<<v1, v2>>
                self.bump();
                let body = self.parse_expr(0)?;
                self.expect(TokenKind::RBracket)?;
                let sub = self.expect_ident()?;
                let subscript = if sub == "_" && *self.peek_kind() == TokenKind::LAngle {
                    // Preserve inline tuple subscript `_<<v1, v2>>` for stutter lowering
                    let tup = self.parse_primary(0)?;
                    if let Expr::Tuple(elems) = tup {
                        let names: Vec<String> = elems
                            .into_iter()
                            .filter_map(|e| match e {
                                Expr::Ident(n) => Some(n),
                                _ => None,
                            })
                            .collect();
                        if !names.is_empty() {
                            format!("__tuple:{}", names.join(","))
                        } else {
                            "__inline_vars".to_string()
                        }
                    } else {
                        "__inline_vars".to_string()
                    }
                } else {
                    let mut s = sub.strip_prefix('_').unwrap_or(&sub).to_string();
                    while *self.peek_kind() == TokenKind::Bang {
                        self.bump();
                        let rhs = self.expect_ident()?;
                        s.push('!');
                        s.push_str(&rhs);
                    }
                    s
                };
                return Ok(Expr::AlwaysAction {
                    body: Box::new(body),
                    subscript,
                });
            }
            let expr = if matches!(self.peek_kind(), TokenKind::And | TokenKind::Or) {
                let bcol = self.peek().col;
                self.parse_expr(bcol)?
            } else {
                self.parse_unary(min_col)?
            };
            return Ok(Expr::Always(Box::new(expr)));
        }
        self.parse_postfix(min_col)
    }

    fn parse_postfix(&mut self, min_col: usize) -> Result<Expr, String> {
        let mut expr = self.parse_primary(min_col)?;
        loop {
            match self.peek_kind() {
                TokenKind::LBracket => {
                    self.bump();
                    let first_arg = self.parse_expr(0)?;
                    let arg = if *self.peek_kind() == TokenKind::Comma {
                        let mut args = vec![first_arg];
                        while *self.peek_kind() == TokenKind::Comma {
                            self.bump();
                            args.push(self.parse_expr(0)?);
                        }
                        Expr::Tuple(args)
                    } else {
                        first_arg
                    };
                    self.expect(TokenKind::RBracket)?;
                    expr = Expr::FuncApp {
                        func: Box::new(expr),
                        arg: Box::new(arg),
                    };
                }
                TokenKind::Dot => {
                    self.bump();
                    let field = self.expect_ident()?;
                    expr = Expr::FieldAccess {
                        base: Box::new(expr),
                        field,
                    };
                }
                TokenKind::Prime => {
                    self.bump();
                    expr = match expr {
                        Expr::Ident(n) => Expr::Prime(n),
                        other => Expr::Unary {
                            op: UnOp::Prime,
                            expr: Box::new(other),
                        },
                    };
                }
                TokenKind::Bang => {
                    self.bump();
                    let rhs = if let TokenKind::Int(n) = *self.peek_kind() {
                        self.bump();
                        n.to_string()
                    } else {
                        self.expect_ident()?
                    };
                    let lhs_name = match expr {
                        Expr::Ident(n) => n,
                        _ => "mod".to_string(),
                    };
                    let qname = format!("{}!{}", lhs_name, rhs);
                    if *self.peek_kind() == TokenKind::LParen {
                        self.bump();
                        let mut args = Vec::new();
                        if *self.peek_kind() != TokenKind::RParen {
                            args.push(self.parse_call_arg()?);
                            while *self.peek_kind() == TokenKind::Comma {
                                self.bump();
                                args.push(self.parse_call_arg()?);
                            }
                        }
                        self.expect(TokenKind::RParen)?;
                        expr = Expr::Call { name: qname, args };
                    } else if *self.peek_kind() == TokenKind::Prime {
                        self.bump();
                        expr = Expr::Prime(qname);
                    } else {
                        expr = Expr::Ident(qname);
                    }
                }
                _ => break,
            }
        }
        Ok(expr)
    }

    fn parse_primary(&mut self, min_col: usize) -> Result<Expr, String> {
        let tok = self.peek().clone();
        match tok.kind {
            TokenKind::True => {
                self.bump();
                Ok(Expr::Bool(true))
            }
            TokenKind::False => {
                self.bump();
                Ok(Expr::Bool(false))
            }
            TokenKind::Int(v) => {
                self.bump();
                Ok(Expr::Int(v))
            }
            TokenKind::Str(s) => {
                self.bump();
                Ok(Expr::Str(s))
            }
            TokenKind::At => {
                self.bump();
                Ok(Expr::At)
            }
            TokenKind::If
            | TokenKind::Case
            | TokenKind::Let
            | TokenKind::Lambda
            | TokenKind::Choose
            | TokenKind::Exists
            | TokenKind::Forall => self.parse_control_or_quantifier(min_col),
            TokenKind::Unchanged => {
                self.bump();
                if *self.peek_kind() == TokenKind::LAngle {
                    self.bump();
                    let mut elems = Vec::new();
                    if *self.peek_kind() != TokenKind::RAngle {
                        elems.push(self.parse_expr(0)?);
                        while *self.peek_kind() == TokenKind::Comma {
                            self.bump();
                            elems.push(self.parse_expr(0)?);
                        }
                    }
                    self.expect(TokenKind::RAngle)?;
                    Ok(Expr::Unchanged(elems))
                } else {
                    let e = self.parse_primary(min_col)?;
                    Ok(Expr::Unchanged(vec![e]))
                }
            }
            TokenKind::LAngle => {
                self.bump();
                let mut elems = Vec::new();
                if *self.peek_kind() != TokenKind::RAngle {
                    elems.push(self.parse_expr(0)?);
                    while *self.peek_kind() == TokenKind::Comma {
                        self.bump();
                        elems.push(self.parse_expr(0)?);
                    }
                }
                self.expect(TokenKind::RAngle)?;
                Ok(Expr::Tuple(elems))
            }
            TokenKind::LBrace => {
                self.bump();
                if *self.peek_kind() == TokenKind::RBrace {
                    self.bump();
                    return Ok(Expr::SetEnum(Vec::new()));
                }
                // Check for set comprehension: {x \in S : pred}
                if matches!(self.peek_kind(), TokenKind::Ident(_))
                    && *self.peek_at(1) == TokenKind::InOp
                {
                    let var = self.expect_ident()?;
                    self.expect(TokenKind::InOp)?;
                    let domain = self.parse_expr(0)?;
                    self.expect(TokenKind::Colon)?;
                    let pred = self.parse_expr(0)?;
                    self.expect(TokenKind::RBrace)?;
                    return Ok(Expr::SetFilter {
                        var,
                        domain: Box::new(domain),
                        pred: Box::new(pred),
                    });
                }
                let first_expr = self.parse_expr(0)?;
                if *self.peek_kind() == TokenKind::Colon {
                    // Set map comprehension: {expr : x \in S, y \in T} or {expr : <<x, y>> \in A \X B}
                    self.bump();
                    let binders = self.parse_func_binders()?;
                    self.expect(TokenKind::RBrace)?;
                    return Ok(Expr::SetMap {
                        body: Box::new(first_expr),
                        binders,
                    });
                }
                let mut elems = vec![first_expr];
                while *self.peek_kind() == TokenKind::Comma {
                    self.bump();
                    elems.push(self.parse_expr(0)?);
                }
                self.expect(TokenKind::RBrace)?;
                Ok(Expr::SetEnum(elems))
            }
            TokenKind::LParen => {
                self.bump();
                let inner = self.parse_expr(0)?;
                self.expect(TokenKind::RParen)?;
                Ok(inner)
            }
            TokenKind::LBracket => {
                // Can be:
                // 1) [x \in D |-> body]         (function construct)
                // 2) [f |-> e, g |-> e2]        (record literal)
                // 3) [f : S, g : T]             (record set)
                // 4) [base EXCEPT ![k] = v]     (function/record except)
                // 5) [D -> C]                   (function set with arbitrary domain expr D)
                self.bump();
                // Check for function constructor: `[x \in S |-> body]`, `[x, y \in S |-> body]`, or `[<<x, y>> \in A \X B |-> body]`
                if (matches!(self.peek_kind(), TokenKind::Ident(_))
                    && (*self.peek_at(1) == TokenKind::InOp
                        || (*self.peek_at(1) == TokenKind::Comma
                            && self.looks_like_func_construct_binders())))
                    || (*self.peek_kind() == TokenKind::LAngle
                        && self.looks_like_tuple_func_construct())
                {
                    let binders = self.parse_func_binders()?;
                    self.expect(TokenKind::MapsTo)?;
                    let mut body = self.parse_expr(0)?;
                    self.expect(TokenKind::RBracket)?;
                    for (var, domain) in binders.into_iter().rev() {
                        body = Expr::FuncConstruct {
                            var,
                            domain: Box::new(domain),
                            body: Box::new(body),
                        };
                    }
                    return Ok(body);
                }
                if matches!(self.peek_kind(), TokenKind::Ident(_))
                    && matches!(self.peek_at(1), TokenKind::MapsTo | TokenKind::Colon)
                {
                    let first = self.expect_ident()?;
                    if *self.peek_kind() == TokenKind::MapsTo {
                        self.bump();
                        let val = self.parse_expr(0)?;
                        let mut fields = vec![(first, val)];
                        while *self.peek_kind() == TokenKind::Comma {
                            self.bump();
                            let fname = self.expect_ident()?;
                            self.expect(TokenKind::MapsTo)?;
                            let fval = self.parse_expr(0)?;
                            fields.push((fname, fval));
                        }
                        self.expect(TokenKind::RBracket)?;
                        return Ok(Expr::Record(fields));
                    } else if *self.peek_kind() == TokenKind::Colon {
                        self.bump();
                        let fset = self.parse_expr(0)?;
                        let mut fields = vec![(first, fset)];
                        while *self.peek_kind() == TokenKind::Comma {
                            self.bump();
                            let fname = self.expect_ident()?;
                            self.expect(TokenKind::Colon)?;
                            let fs = self.parse_expr(0)?;
                            fields.push((fname, fs));
                        }
                        self.expect(TokenKind::RBracket)?;
                        return Ok(Expr::RecordSet(fields));
                    }
                }
                let base_or_dom = self.parse_expr(0)?;
                if *self.peek_kind() == TokenKind::Except {
                    self.bump();
                    let mut updates = Vec::new();
                    loop {
                        self.expect(TokenKind::Bang)?;
                        let mut steps = Vec::new();
                        loop {
                            if *self.peek_kind() == TokenKind::LBracket {
                                self.bump();
                                let first_k = self.parse_expr(0)?;
                                if *self.peek_kind() == TokenKind::Comma {
                                    let mut ks = vec![first_k];
                                    while *self.peek_kind() == TokenKind::Comma {
                                        self.bump();
                                        ks.push(self.parse_expr(0)?);
                                    }
                                    self.expect(TokenKind::RBracket)?;
                                    for k in ks {
                                        steps.push(ExceptStep::Index(k));
                                    }
                                } else {
                                    self.expect(TokenKind::RBracket)?;
                                    steps.push(ExceptStep::Index(first_k));
                                }
                            } else if *self.peek_kind() == TokenKind::Dot {
                                self.bump();
                                let f = self.expect_ident()?;
                                steps.push(ExceptStep::Field(f));
                            } else {
                                break;
                            }
                        }
                        if steps.is_empty() {
                            return Err(format!(
                                "Expected '[key]' or '.field' after '!' in EXCEPT at {}:{}",
                                self.peek().line,
                                self.peek().col
                            ));
                        }
                        self.expect(TokenKind::Eq)?;
                        let v = self.parse_expr(0)?;
                        updates.push((steps, v));
                        if *self.peek_kind() == TokenKind::Comma {
                            self.bump();
                        } else {
                            break;
                        }
                    }
                    self.expect(TokenKind::RBracket)?;
                    return Ok(Expr::FuncExcept {
                        base: Box::new(base_or_dom),
                        updates,
                    });
                }
                self.expect(TokenKind::Arrow)?;
                let codomain = self.parse_expr(0)?;
                self.expect(TokenKind::RBracket)?;
                Ok(Expr::FuncSet {
                    domain: Box::new(base_or_dom),
                    codomain: Box::new(codomain),
                })
            }
            TokenKind::Ident(name) => {
                self.bump();
                if *self.peek_kind() == TokenKind::ColonColon {
                    // TLA+ subexpression label: `P0:: expr`
                    self.bump();
                    return self.parse_expr(min_col);
                }
                if let Some(sub) = name.strip_prefix("WF_") {
                    let mut full_sub = if sub.is_empty() && *self.peek_kind() == TokenKind::LAngle {
                        let _ = self.parse_primary(0)?;
                        "__inline_vars".to_string()
                    } else {
                        sub.to_string()
                    };
                    while *self.peek_kind() == TokenKind::Bang {
                        self.bump();
                        let rhs = self.expect_ident()?;
                        full_sub.push('!');
                        full_sub.push_str(&rhs);
                    }
                    if *self.peek_kind() == TokenKind::LParen {
                        self.bump();
                        let act = self.parse_expr(0)?;
                        self.expect(TokenKind::RParen)?;
                        return Ok(Expr::WeakFairness {
                            subscript: full_sub,
                            action: Box::new(act),
                        });
                    }
                }
                if let Some(sub) = name.strip_prefix("SF_") {
                    let mut full_sub = if sub.is_empty() && *self.peek_kind() == TokenKind::LAngle {
                        let _ = self.parse_primary(0)?;
                        "__inline_vars".to_string()
                    } else {
                        sub.to_string()
                    };
                    while *self.peek_kind() == TokenKind::Bang {
                        self.bump();
                        let rhs = self.expect_ident()?;
                        full_sub.push('!');
                        full_sub.push_str(&rhs);
                    }
                    if *self.peek_kind() == TokenKind::LParen {
                        self.bump();
                        let act = self.parse_expr(0)?;
                        self.expect(TokenKind::RParen)?;
                        return Ok(Expr::StrongFairness {
                            subscript: full_sub,
                            action: Box::new(act),
                        });
                    }
                }
                if *self.peek_kind() == TokenKind::Prime {
                    self.bump();
                    Ok(Expr::Prime(name))
                } else if *self.peek_kind() == TokenKind::LParen {
                    self.bump();
                    let mut args = Vec::new();
                    if *self.peek_kind() != TokenKind::RParen {
                        args.push(self.parse_call_arg()?);
                        while *self.peek_kind() == TokenKind::Comma {
                            self.bump();
                            args.push(self.parse_call_arg()?);
                        }
                    }
                    self.expect(TokenKind::RParen)?;
                    Ok(Expr::Call { name, args })
                } else {
                    Ok(Expr::Ident(name))
                }
            }
            other => Err(format!(
                "Unexpected token {:?} in expression at {}:{}",
                other, tok.line, tok.col
            )),
        }
    }

    fn parse_call_arg(&mut self) -> Result<Expr, String> {
        // Higher-order infix operator argument, e.g. `FoldFunctionOnSet(+, 0, f, S)`
        let infix_op = match self.peek_kind() {
            TokenKind::Plus => Some(BinOp::Add),
            TokenKind::Minus => Some(BinOp::Sub),
            TokenKind::Star => Some(BinOp::Mul),
            TokenKind::Div => Some(BinOp::Div),
            TokenKind::Percent => Some(BinOp::Mod),
            TokenKind::Caret => Some(BinOp::Pow),
            TokenKind::Cup => Some(BinOp::SetCup),
            TokenKind::Cap => Some(BinOp::SetCap),
            TokenKind::Backslash => Some(BinOp::SetMinus),
            TokenKind::And => Some(BinOp::And),
            TokenKind::Or => Some(BinOp::Or),
            TokenKind::SeqConcat => Some(BinOp::SeqConcat),
            _ => None,
        };
        if let Some(op) = infix_op {
            if matches!(self.peek_at(1), TokenKind::Comma | TokenKind::RParen) {
                self.bump();
                return Ok(Expr::Lambda {
                    params: vec!["__a".to_string(), "__b".to_string()],
                    body: Box::new(Expr::Binary {
                        op,
                        lhs: Box::new(Expr::Ident("__a".to_string())),
                        rhs: Box::new(Expr::Ident("__b".to_string())),
                    }),
                });
            }
        }
        self.parse_expr(0)
    }

    fn is_cfg_section_kw(s: &str) -> bool {
        matches!(
            s,
            "INIT"
                | "NEXT"
                | "INVARIANT"
                | "INVARIANTS"
                | "PROPERTY"
                | "PROPERTIES"
                | "SPECIFICATION"
                | "CHECK_DEADLOCK"
                | "SYMMETRY"
                | "CONSTRAINT"
                | "CONSTRAINTS"
                | "ACTION_CONSTRAINT"
                | "ACTION_CONSTRAINTS"
                | "VIEW"
                | "ALIAS"
                | "POSTCONDITION"
        )
    }

    fn parse_cfg_atom(&mut self) -> Result<String, String> {
        match self.peek_kind().clone() {
            TokenKind::Ident(s) | TokenKind::Str(s) => {
                self.bump();
                Ok(s)
            }
            TokenKind::Int(v) => {
                self.bump();
                Ok(v.to_string())
            }
            TokenKind::Minus => {
                self.bump();
                match self.peek_kind().clone() {
                    TokenKind::Int(v) => {
                        self.bump();
                        Ok(format!("-{}", v))
                    }
                    other => Err(format!(
                        "Expected integer after '-' in .cfg, found {:?} at {}:{}",
                        other,
                        self.peek().line,
                        self.peek().col
                    )),
                }
            }
            TokenKind::True => {
                self.bump();
                Ok("TRUE".to_string())
            }
            TokenKind::False => {
                self.bump();
                Ok("FALSE".to_string())
            }
            other => Err(format!(
                "Expected constant element in .cfg, found {:?} at {}:{}",
                other,
                self.peek().line,
                self.peek().col
            )),
        }
    }

    fn parse_cfg_set_literal(&mut self) -> Result<ConstValue, String> {
        self.expect(TokenKind::LBrace)?;
        if *self.peek_kind() == TokenKind::RBrace {
            self.bump();
            return Ok(ConstValue::ModelSet(Vec::new()));
        }
        if *self.peek_kind() == TokenKind::LBrace {
            let mut subsets = Vec::new();
            loop {
                self.expect(TokenKind::LBrace)?;
                let mut sub = Vec::new();
                if *self.peek_kind() != TokenKind::RBrace {
                    sub.push(self.parse_cfg_atom()?);
                    while *self.peek_kind() == TokenKind::Comma {
                        self.bump();
                        sub.push(self.parse_cfg_atom()?);
                    }
                }
                self.expect(TokenKind::RBrace)?;
                subsets.push(sub);
                if *self.peek_kind() == TokenKind::Comma {
                    self.bump();
                } else {
                    break;
                }
            }
            self.expect(TokenKind::RBrace)?;
            return Ok(ConstValue::SetOfSets(subsets));
        }
        let mut elems = vec![self.parse_cfg_atom()?];
        while *self.peek_kind() == TokenKind::Comma {
            self.bump();
            elems.push(self.parse_cfg_atom()?);
        }
        self.expect(TokenKind::RBrace)?;
        Ok(ConstValue::ModelSet(elems))
    }

    fn parse_config(&mut self) -> Result<ConfigAst, String> {
        let mut specification: Option<String> = None;
        let mut init = String::new();
        let mut next = String::new();
        let mut invariants = Vec::new();
        let mut properties = Vec::new();
        let mut constraints = Vec::new();
        let mut action_constraints = Vec::new();
        let mut constants = BTreeMap::new();
        let mut op_overrides = BTreeMap::new();
        let mut check_deadlock: Option<bool> = None;
        let mut symmetry: Option<String> = None;

        while *self.peek_kind() != TokenKind::Eof {
            let tok = self.peek().clone();
            match tok.kind {
                TokenKind::Constants => {
                    self.bump();
                    while let TokenKind::Ident(_) = self.peek_kind() {
                        let is_eq = *self.peek_at(1) == TokenKind::Eq;
                        let is_override = *self.peek_at(1) == TokenKind::LArrow;
                        if !is_eq && !is_override {
                            break;
                        }
                        let cname = self.expect_ident()?;
                        self.bump(); // '=' or '<-'
                        if is_override {
                            // Optional module qualifier: `X <- [Mod] Op`
                            if *self.peek_kind() == TokenKind::LBracket {
                                self.bump();
                                let _ = self.expect_ident()?;
                                self.expect(TokenKind::RBracket)?;
                            }
                            match self.peek_kind().clone() {
                                TokenKind::LBrace => {
                                    let val = self.parse_cfg_set_literal()?;
                                    constants.insert(cname, val);
                                }
                                TokenKind::Int(v) => {
                                    self.bump();
                                    constants.insert(cname, ConstValue::Int(v));
                                }
                                TokenKind::Minus => {
                                    self.bump();
                                    if let TokenKind::Int(v) = self.peek_kind().clone() {
                                        self.bump();
                                        constants.insert(cname, ConstValue::SignedInt(-(v as i64)));
                                    } else {
                                        return Err(format!(
                                            "Expected integer after '-' in .cfg at {}:{}",
                                            self.peek().line,
                                            self.peek().col
                                        ));
                                    }
                                }
                                TokenKind::True => {
                                    self.bump();
                                    constants.insert(cname, ConstValue::Bool(true));
                                }
                                TokenKind::False => {
                                    self.bump();
                                    constants.insert(cname, ConstValue::Bool(false));
                                }
                                TokenKind::Str(s) => {
                                    self.bump();
                                    constants.insert(cname, ConstValue::ModelValue(s));
                                }
                                TokenKind::Ident(_) => {
                                    let target = self.expect_cfg_ident()?;
                                    op_overrides.insert(cname, target);
                                }
                                other => {
                                    return Err(format!(
                                        "Unsupported CONSTANT override {:?} in .cfg at {}:{}",
                                        other,
                                        self.peek().line,
                                        self.peek().col
                                    ));
                                }
                            }
                        } else {
                            match self.peek_kind().clone() {
                                TokenKind::LBrace => {
                                    let val = self.parse_cfg_set_literal()?;
                                    constants.insert(cname, val);
                                }
                                TokenKind::Int(v) => {
                                    self.bump();
                                    constants.insert(cname, ConstValue::Int(v));
                                }
                                TokenKind::Minus => {
                                    self.bump();
                                    if let TokenKind::Int(v) = self.peek_kind().clone() {
                                        self.bump();
                                        constants.insert(cname, ConstValue::SignedInt(-(v as i64)));
                                    } else {
                                        return Err(format!(
                                            "Expected integer after '-' in .cfg at {}:{}",
                                            self.peek().line,
                                            self.peek().col
                                        ));
                                    }
                                }
                                TokenKind::True => {
                                    self.bump();
                                    constants.insert(cname, ConstValue::Bool(true));
                                }
                                TokenKind::False => {
                                    self.bump();
                                    constants.insert(cname, ConstValue::Bool(false));
                                }
                                TokenKind::Ident(s) | TokenKind::Str(s) => {
                                    self.bump();
                                    constants.insert(cname, ConstValue::ModelValue(s));
                                }
                                other => {
                                    return Err(format!(
                                        "Unsupported CONSTANT value {:?} in .cfg at {}:{}",
                                        other,
                                        self.peek().line,
                                        self.peek().col
                                    ));
                                }
                            }
                        }
                    }
                }
                TokenKind::Ident(ref kw) if kw == "SPECIFICATION" => {
                    self.bump();
                    specification = Some(self.expect_cfg_ident()?);
                }
                TokenKind::Ident(ref kw) if kw == "CHECK_DEADLOCK" => {
                    self.bump();
                    match self.peek_kind() {
                        TokenKind::True => {
                            self.bump();
                            check_deadlock = Some(true);
                        }
                        TokenKind::False => {
                            self.bump();
                            check_deadlock = Some(false);
                        }
                        other => {
                            return Err(format!(
                                "Expected TRUE or FALSE after CHECK_DEADLOCK, found {:?} at {}:{}",
                                other,
                                self.peek().line,
                                self.peek().col
                            ));
                        }
                    }
                }
                TokenKind::Ident(ref kw) if kw == "SYMMETRY" => {
                    self.bump();
                    symmetry = Some(self.expect_cfg_ident()?);
                }
                TokenKind::Ident(ref kw) if kw == "INIT" => {
                    self.bump();
                    init = self.expect_cfg_ident()?;
                }
                TokenKind::Ident(ref kw) if kw == "NEXT" => {
                    self.bump();
                    next = self.expect_cfg_ident()?;
                }
                TokenKind::Ident(ref kw) if kw == "INVARIANT" || kw == "INVARIANTS" => {
                    self.bump();
                    while let TokenKind::Ident(ref s) = self.peek_kind() {
                        if Self::is_cfg_section_kw(s) {
                            break;
                        }
                        invariants.push(self.expect_cfg_ident()?);
                    }
                }
                TokenKind::Ident(ref kw) if kw == "PROPERTY" || kw == "PROPERTIES" => {
                    self.bump();
                    while let TokenKind::Ident(ref s) = self.peek_kind() {
                        if Self::is_cfg_section_kw(s) {
                            break;
                        }
                        properties.push(self.expect_cfg_ident()?);
                    }
                }
                TokenKind::Ident(ref kw) if kw == "CONSTRAINT" || kw == "CONSTRAINTS" => {
                    self.bump();
                    while let TokenKind::Ident(ref s) = self.peek_kind() {
                        if Self::is_cfg_section_kw(s) {
                            break;
                        }
                        constraints.push(self.expect_cfg_ident()?);
                    }
                }
                TokenKind::Ident(ref kw)
                    if kw == "ACTION_CONSTRAINT" || kw == "ACTION_CONSTRAINTS" =>
                {
                    self.bump();
                    while let TokenKind::Ident(ref s) = self.peek_kind() {
                        if Self::is_cfg_section_kw(s) {
                            break;
                        }
                        action_constraints.push(self.expect_cfg_ident()?);
                    }
                }
                TokenKind::Ident(ref kw) if kw == "ALIAS" || kw == "POSTCONDITION" => {
                    self.bump();
                    while let TokenKind::Ident(ref s) = self.peek_kind() {
                        if Self::is_cfg_section_kw(s) {
                            break;
                        }
                        let _ = self.expect_cfg_ident()?;
                    }
                }
                other => {
                    return Err(format!(
                        "Unexpected token {:?} in .cfg at {}:{}",
                        other, tok.line, tok.col
                    ));
                }
            }
        }

        if specification.is_none() && (init.is_empty() || next.is_empty()) {
            return Err("Config file must specify SPECIFICATION or both INIT and NEXT".to_string());
        }

        Ok(ConfigAst {
            specification,
            init,
            next,
            invariants,
            properties,
            constraints,
            action_constraints,
            constants,
            op_overrides,
            check_deadlock,
            symmetry,
        })
    }

    fn looks_like_func_construct_binders(&self) -> bool {
        let mut off = 0usize;
        while off < 64 {
            match self.peek_at(off) {
                TokenKind::Ident(_) => off += 1,
                TokenKind::Comma => off += 1,
                TokenKind::InOp => return true,
                _ => return false,
            }
        }
        false
    }

    fn looks_like_tuple_func_construct(&self) -> bool {
        if *self.peek_at(0) != TokenKind::LAngle {
            return false;
        }
        let mut off = 1usize;
        while off < 32 {
            match self.peek_at(off) {
                TokenKind::Ident(_) | TokenKind::Comma => off += 1,
                TokenKind::RAngle => return *self.peek_at(off + 1) == TokenKind::InOp,
                _ => return false,
            }
        }
        false
    }
}

pub fn parse_module(src: &str) -> Result<ModuleAst, String> {
    let tokens = tokenize_module(src)?;
    let mut parser = Parser::new(tokens);
    parser.parse_module()
}

pub fn parse_config(src: &str) -> Result<ConfigAst, String> {
    let tokens = tokenize(src)?;
    let mut parser = Parser::new(tokens);
    parser.parse_config()
}
