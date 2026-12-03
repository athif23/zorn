use std::collections::BTreeMap;

#[derive(Debug, Clone)]
pub struct InstanceDecl {
    pub alias: Option<String>,
    pub params: Vec<String>,
    pub module: String,
    pub substitutions: Vec<(String, Expr)>,
}

#[derive(Debug, Clone)]
pub struct ModuleAst {
    pub name: String,
    pub extends: Vec<String>,
    pub constants: Vec<String>,
    pub variables: Vec<String>,
    pub instances: Vec<InstanceDecl>,
    pub defs: Vec<OpDef>,
}

#[derive(Debug, Clone)]
pub struct OpDef {
    pub name: String,
    pub params: Vec<String>,
    pub body: Expr,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BinOp {
    And,
    Or,
    Implies,
    Iff,
    LeadsTo,
    Eq,
    Neq,
    Lt,
    Le,
    Gt,
    Ge,
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Pow,
    SeqConcat,
    In,
    NotIn,
    SetMinus,
    SetCap,
    SetCup,
    SubsetEq,
    ColonGt,
    AtAt,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UnOp {
    Not,
    Neg,
    Prime,
}

#[derive(Debug, Clone)]
pub enum ExceptStep {
    Index(Expr),
    Field(String),
}

#[derive(Debug, Clone)]
pub enum Expr {
    Bool(bool),
    Int(u64),
    Str(String),
    Ident(String),
    Prime(String),
    At,
    Tuple(Vec<Expr>),
    Cartesian(Vec<Expr>),
    SetEnum(Vec<Expr>),
    SetFilter {
        var: String,
        domain: Box<Expr>,
        pred: Box<Expr>,
    },
    SetMap {
        body: Box<Expr>,
        binders: Vec<(String, Expr)>,
    },
    Subset(Box<Expr>),
    FuncSet {
        domain: Box<Expr>,
        codomain: Box<Expr>,
    },
    Record(Vec<(String, Expr)>),
    RecordSet(Vec<(String, Expr)>),
    Domain(Box<Expr>),
    Choose {
        var: String,
        domain: Box<Expr>,
        body: Box<Expr>,
    },
    BigUnion(Box<Expr>),
    Enabled(Box<Expr>),
    Always(Box<Expr>),
    AlwaysEventually(Box<Expr>),
    Eventually(Box<Expr>),
    FieldAccess {
        base: Box<Expr>,
        field: String,
    },
    Call {
        name: String,
        args: Vec<Expr>,
    },
    Unary {
        op: UnOp,
        expr: Box<Expr>,
    },
    Binary {
        op: BinOp,
        lhs: Box<Expr>,
        rhs: Box<Expr>,
    },
    Range {
        lo: Box<Expr>,
        hi: Box<Expr>,
    },
    If {
        cond: Box<Expr>,
        then_br: Box<Expr>,
        else_br: Box<Expr>,
    },
    Case {
        arms: Vec<(Expr, Expr)>,
        other: Option<Box<Expr>>,
    },
    Let {
        defs: Vec<OpDef>,
        body: Box<Expr>,
    },
    Lambda {
        params: Vec<String>,
        body: Box<Expr>,
    },
    Exists {
        var: String,
        domain: Box<Expr>,
        body: Box<Expr>,
    },
    Forall {
        var: String,
        domain: Box<Expr>,
        body: Box<Expr>,
    },
    FuncConstruct {
        var: String,
        domain: Box<Expr>,
        body: Box<Expr>,
    },
    FuncApp {
        func: Box<Expr>,
        arg: Box<Expr>,
    },
    FuncExcept {
        base: Box<Expr>,
        updates: Vec<(Vec<ExceptStep>, Expr)>,
    },
    Unchanged(Vec<Expr>),
    AlwaysAction {
        body: Box<Expr>,
        subscript: String,
    },
    WeakFairness {
        subscript: String,
        action: Box<Expr>,
    },
    StrongFairness {
        subscript: String,
        action: Box<Expr>,
    },
}

#[derive(Debug, Clone)]
pub enum ConstValue {
    Bool(bool),
    Int(u64),
    SignedInt(i64),
    ModelValue(String),
    ModelSet(Vec<String>),
    SetOfSets(Vec<Vec<String>>),
}

#[derive(Debug, Clone)]
pub struct ConfigAst {
    pub specification: Option<String>,
    pub init: String,
    pub next: String,
    pub invariants: Vec<String>,
    pub properties: Vec<String>,
    pub constraints: Vec<String>,
    pub action_constraints: Vec<String>,
    pub constants: BTreeMap<String, ConstValue>,
    pub op_overrides: BTreeMap<String, String>,
    pub check_deadlock: Option<bool>,
    pub symmetry: Option<String>,
}
