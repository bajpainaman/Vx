//===- saga.rs - Vx Compiler -----------------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The checks for a program that runs steps on chains (E6043, E6044 and E6045).
//
// A chain is a topology whose declaration has a `chain:` field. Code runs on a chain only as a
// step: `spawn on(Chain::Base) undoable level(fresh) { .. }`. A program with steps on chains is a
// saga: undoable steps, then one pivot, then retryable steps. Each step says the lowest data
// level that it reads, and the result of a step is data at the level of that step.
// `docs/lang/chain_steps.md` gives the rules and the reasons for them.
//
// The checks read the syntax before type checking, one function at a time, so the functions are
// still checked in parallel. Every step is in `main`, which nothing can call, so one function
// holds the whole saga.
//
//===----------------------------------------------------------------------===//
use crate::arch::TopologyDecl;
use crate::diagnostic::{DiagnosticCode, DiagnosticsVec, SourceSpan};
use crate::symbol::Symbol;
use crate::syntax::{
    visit_expr, visit_exprs, ChainStep, DataLevel, Expr, Function, Pattern, Program, Span,
    SpawnOnExpr, Statement, StepKind, Topology,
};
use std::collections::{BTreeMap, HashMap, HashSet};

/// Where a node starts in the source. It tells two spawns apart, and it sorts in the order of
/// the source.
type Place = (usize, usize, u32);

fn place(span: &Span) -> Place {
    (span.line, span.column, span.expansion)
}

/// A step on a chain.
struct Step {
    span: Span,
    step: ChainStep,
    /// The name in `Chain::Base`.
    name: Symbol,
    /// The `chain:` id of that topology. `None` when it is not a chain, which is E6043.
    chain: Option<Symbol>,
}

/// The level of the chain data in a value, and the line of the step that the data comes from.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Held {
    level: DataLevel,
    from_line: usize,
}

/// The lower of two levels. `None` is a value that holds no data from a chain. Of two equal
/// levels, the first is kept.
fn lower(a: Option<Held>, b: Option<Held>) -> Option<Held> {
    match (a, b) {
        (Some(x), Some(y)) => Some(if y.level < x.level { y } else { x }),
        (x, None) => x,
        (None, y) => y,
    }
}

/// The name in `Topology::X`, `Topology::X[i]` and `Topology::X[a..b]`.
fn custom_name(top: &Topology) -> Option<&Symbol> {
    match top {
        Topology::Custom(name, _) => Some(name),
        Topology::Slice(inner, ..) => custom_name(inner),
        _ => None,
    }
}

/// Check the steps on chains in `func` (E6043, E6044, E6045). A function with no step and no
/// spawn on a chain gets no diagnostic.
pub fn check_saga(
    func: &Function,
    topologies: &HashMap<Symbol, &TopologyDecl>,
    errors: &mut DiagnosticsVec,
) {
    let chain_of = |name: &Symbol| {
        topologies
            .get(name)
            .and_then(|t| t.descriptor.chain.clone())
    };

    // A function on a chain would run its whole body there, outside the saga.
    if let Some(name) = custom_name(&func.topology) {
        if chain_of(name).is_some() {
            errors.error_with_code(
                DiagnosticCode::E6043,
                format!(
                    "`{name}` is a chain, so a function cannot run on it. Remove \
                     `on Topology::{name}`, and put the code for the chain in a step, such as \
                     `spawn on(Chain::{name}) undoable level(fresh) {{ .. }}`"
                ),
                Some(at(&func.span)),
            );
        }
    }

    // Every step, in the order of the program after macro expansion. E6043 for a spawn on a
    // chain that is not a step, and for a step on a topology that is not a chain.
    let mut steps: Vec<Step> = Vec::new();
    visit_exprs(&func.body, &mut |e| {
        let Expr::SpawnOn(spawn) = e else { return };
        let Some(name) = custom_name(&spawn.top) else {
            return;
        };
        match &spawn.step {
            Some(step) => {
                let chain = chain_of(name);
                if chain.is_none() {
                    let message = if topologies.contains_key(name) {
                        format!(
                            "`{name}` is not a chain: its `Topology` declaration has no \
                             `chain:` field. A step runs only on a chain"
                        )
                    } else {
                        format!(
                            "`{name}` names no chain. Declare it as a `Topology` with a \
                             `chain:` field"
                        )
                    };
                    errors.error_with_code(DiagnosticCode::E6043, message, Some(at(&spawn.span)));
                }
                steps.push(Step {
                    span: spawn.span,
                    step: step.clone(),
                    name: name.clone(),
                    chain,
                });
            }
            None if chain_of(name).is_some() => {
                errors.error_with_code(
                    DiagnosticCode::E6043,
                    format!(
                        "`{name}` is a chain, so code runs on it only as a step. Write \
                         `spawn on(Chain::{name})` and the kind of the step, such as `undoable`"
                    ),
                    Some(at(&spawn.span)),
                );
            }
            None => {}
        }
    });
    if steps.is_empty() {
        return;
    }

    if func.name.as_ref() != "main" {
        errors.error_with_code(
            DiagnosticCode::E6044,
            "a step on a chain must be in `main`, so that the compiler checks all the steps of \
             the saga together",
            Some(at(&steps[0].span)),
        );
        return;
    }

    check_shape(&func.body, &steps, errors);
    check_levels(&func.body, &steps, errors);
}

/// The first step on a chain in `program`. The driver refuses to generate code for it.
pub fn first_chain_step(program: &Program) -> Option<Span> {
    let mut first = None;
    for f in &program.functions {
        visit_exprs(&f.body, &mut |e| {
            if let Expr::SpawnOn(s) = e {
                if s.step.is_some() && first.is_none() {
                    first = Some(s.span);
                }
            }
        });
    }
    first
}

/// Adds the place of each spawn in `stmts` and `ret`, at any depth, to `out`.
fn spawns_in(stmts: &[Statement], ret: Option<&Expr>, out: &mut HashSet<Place>) {
    let mut mark = |e: &Expr| {
        if let Expr::SpawnOn(s) = e {
            out.insert(place(&s.span));
        }
    };
    visit_exprs(stmts, &mut mark);
    if let Some(r) = ret {
        visit_expr(r, &mut mark);
    }
}

/// For each loop in `stmts`, at any depth, adds the places of the spawns in its body to `out`.
fn spawns_in_loops(stmts: &[Statement], out: &mut Vec<HashSet<Place>>) {
    for s in stmts {
        let body = match s {
            Statement::ForLoop(l) => Some(&l.body),
            Statement::Loop(l) => Some(&l.body),
            _ => None,
        };
        if let Some(body) = body {
            let mut inside = HashSet::new();
            spawns_in(body, None, &mut inside);
            out.push(inside);
            spawns_in_loops(body, out);
        }
        for e in statement_exprs(s) {
            loops_in_expr(e, out);
        }
    }
}

/// `spawns_in_loops` for the loops in the blocks of `e`, such as the body of an `if`.
fn loops_in_expr(e: &Expr, out: &mut Vec<HashSet<Place>>) {
    let block = |stmts: &[Statement], ret: Option<&Expr>, out: &mut Vec<HashSet<Place>>| {
        spawns_in_loops(stmts, out);
        if let Some(r) = ret {
            loops_in_expr(r, out);
        }
    };
    match e {
        Expr::If(i) => {
            loops_in_expr(&i.cond, out);
            block(&i.then_block, None, out);
            if let Some(b) = &i.else_block {
                block(b, None, out);
            }
        }
        Expr::Match(m) => {
            loops_in_expr(&m.expr, out);
            for arm in &m.arms {
                block(&arm.body, None, out);
            }
        }
        Expr::UnsafeBlock(b) => block(&b.stmts, b.ret.as_deref(), out),
        Expr::TaskBlock(b) => block(&b.stmts, b.ret.as_deref(), out),
        Expr::ComptimeBlock(b) => block(&b.stmts, b.ret.as_deref(), out),
        Expr::SpawnOn(b) => block(&b.stmts, b.ret.as_deref(), out),
        Expr::Closure(c) => loops_in_expr(&c.body, out),
        _ => {
            for x in direct_children(e) {
                loops_in_expr(x, out);
            }
        }
    }
}

/// The saga's shape (E6044): exactly one pivot when the steps are on more than one chain, the
/// pivot outside loops, undoable steps before it and retryable steps after it, and no step in a
/// closure, in a task or in another spawn.
fn check_shape(body: &[Statement], steps: &[Step], errors: &mut DiagnosticsVec) {
    // A closure or a task can run at any time, and a step in another spawn would start from a
    // chain or a device. In each, the compiler cannot tell where the step comes in the saga.
    let mut hidden: HashSet<Place> = HashSet::new();
    visit_exprs(body, &mut |e| match e {
        Expr::Closure(c) => spawns_in(&[], Some(&c.body), &mut hidden),
        Expr::TaskBlock(t) => spawns_in(&t.stmts, t.ret.as_deref(), &mut hidden),
        Expr::SpawnOn(s) => spawns_in(&s.stmts, s.ret.as_deref(), &mut hidden),
        _ => {}
    });
    let mut any_hidden = false;
    for s in steps {
        if hidden.contains(&place(&s.span)) {
            any_hidden = true;
            errors.error_with_code(
                DiagnosticCode::E6044,
                "a step on a chain cannot be in a closure, a task or another `spawn`, because \
                 the compiler cannot find its place in the saga",
                Some(at(&s.span)),
            );
        }
    }
    if any_hidden {
        return;
    }

    let mut loops = Vec::new();
    spawns_in_loops(body, &mut loops);
    let pivots: Vec<&Step> = steps
        .iter()
        .filter(|s| s.step.kind == StepKind::Pivot)
        .collect();
    if let Some(second) = pivots.get(1) {
        errors.error_with_code(
            DiagnosticCode::E6044,
            format!(
                "this is a second pivot. A saga has exactly one pivot: the one step that cannot \
                 be undone. The first pivot is at line {}",
                pivots[0].span.line
            ),
            Some(at(&second.span)),
        );
        return;
    }
    let Some(pivot) = pivots.first() else {
        // Two topologies with one id are one chain.
        let mut chains: Vec<&Symbol> = Vec::new();
        let mut names: Vec<String> = Vec::new();
        for s in steps {
            if let Some(chain) = &s.chain {
                if !chains.contains(&chain) {
                    chains.push(chain);
                    names.push(format!("`{}`", s.name));
                }
            }
        }
        if chains.len() > 1 {
            errors.error_with_code(
                DiagnosticCode::E6044,
                format!(
                    "this program runs steps on more than one chain ({}), but none of its steps \
                     is the pivot. Mark the one step that cannot be undone with `pivot`",
                    names.join(", ")
                ),
                Some(at(&steps[0].span)),
            );
            return;
        }
        check_order_without_a_pivot(steps, &loops, errors);
        return;
    };
    if loops.iter().any(|l| l.contains(&place(&pivot.span))) {
        errors.error_with_code(
            DiagnosticCode::E6044,
            "the pivot is in a loop, so it can run more than once. A saga has exactly one pivot",
            Some(at(&pivot.span)),
        );
    }
    let mut branched: HashSet<Place> = HashSet::new();
    visit_exprs(body, &mut |e| match e {
        Expr::If(i) => {
            spawns_in(&i.then_block, None, &mut branched);
            if let Some(b) = &i.else_block {
                spawns_in(b, None, &mut branched);
            }
        }
        Expr::Match(m) => {
            for arm in &m.arms {
                spawns_in(&arm.body, None, &mut branched);
            }
        }
        // `a && b` and `a || b` skip `b` when `a` gives the result.
        Expr::LogicalOp(l) => spawns_in(&[], Some(&l.rhs), &mut branched),
        _ => {}
    });
    if branched.contains(&place(&pivot.span)) {
        errors.error_with_code(
            DiagnosticCode::E6044,
            "the pivot is in a branch of an `if` or a `match`, or on the right of `&&` or `||`, \
             so a run can skip it. A saga has exactly one pivot, and every run of the saga runs \
             it",
            Some(at(&pivot.span)),
        );
    }
    let mut after = false;
    for s in steps {
        match (s.step.kind, after) {
            (StepKind::Pivot, _) => after = true,
            (StepKind::Undoable, false) | (StepKind::Retryable, true) => {}
            (StepKind::Retryable, false) => {
                errors.error_with_code(
                    DiagnosticCode::E6044,
                    "this step comes before the pivot, so it must be `undoable`: a failure at \
                     the pivot must be able to undo it",
                    Some(at(&s.span)),
                );
            }
            (StepKind::Undoable, true) => {
                errors.error_with_code(
                    DiagnosticCode::E6044,
                    "this step comes after the pivot, so it must be `retryable`: after the \
                     pivot, the saga cannot go back",
                    Some(at(&s.span)),
                );
            }
        }
    }
}

/// A saga with no pivot still undoes its steps in order: a failure undoes the `undoable` steps
/// before it, and it cannot undo a `retryable` step. So every `undoable` step comes before every
/// `retryable` step, also on the next pass of a loop.
fn check_order_without_a_pivot(
    steps: &[Step],
    loops: &[HashSet<Place>],
    errors: &mut DiagnosticsVec,
) {
    let retryable: Vec<&Step> = steps
        .iter()
        .filter(|s| s.step.kind == StepKind::Retryable)
        .collect();
    // `steps` is in the order of the program after macro expansion. The line of a step from a
    // macro is a line of the macro, so it does not give the order.
    let Some(first_index) = steps
        .iter()
        .position(|s| s.step.kind == StepKind::Retryable)
    else {
        return;
    };
    let first = &steps[first_index];
    for (index, s) in steps.iter().enumerate() {
        if s.step.kind != StepKind::Undoable {
            continue;
        }
        let before = if index > first_index {
            Some(first)
        } else {
            // In a loop, the next pass runs this step after each retryable step of the loop.
            loops
                .iter()
                .find(|l| l.contains(&place(&s.span)))
                .and_then(|l| retryable.iter().find(|r| l.contains(&place(&r.span))))
                .copied()
        };
        if let Some(r) = before {
            errors.error_with_code(
                DiagnosticCode::E6044,
                format!(
                    "this `undoable` step can run after the `retryable` step at line {}. A \
                     failure here cannot undo that step, so put the `undoable` steps first",
                    r.span.line
                ),
                Some(at(&s.span)),
            );
        }
    }
}

/// The data levels (E6045): an undoable or a retryable step says its level, a pivot below
/// `final_settled` says `allow_weaker`, and no step reads data below its level without
/// `allow_weaker`.
fn check_levels(body: &[Statement], steps: &[Step], errors: &mut DiagnosticsVec) {
    for s in steps {
        match (s.step.kind, s.step.level) {
            (StepKind::Pivot, Some(level))
                if level < DataLevel::FinalSettled && !s.step.allow_weaker =>
            {
                errors.error_with_code(
                    DiagnosticCode::E6045,
                    format!(
                        "the pivot cannot be undone, so it reads `final_settled` data. To give \
                         it the lower level `{}`, also write `allow_weaker`",
                        level.name()
                    ),
                    Some(at(&s.span)),
                );
            }
            (StepKind::Undoable | StepKind::Retryable, None) => {
                errors.error_with_code(
                    DiagnosticCode::E6045,
                    format!(
                        "this `{}` step does not say which data it can read. Give the lowest \
                         data level, for example `level(fresh)`",
                        s.step.kind.name()
                    ),
                    Some(at(&s.span)),
                );
            }
            _ => {}
        }
    }

    let mut flow = Flow {
        scopes: Vec::new(),
        held: Vec::new(),
        blocks: Vec::new(),
        step: None,
        below: BTreeMap::new(),
    };
    flow.walk_stmts(body, None);
    for b in flow.below.into_values() {
        errors.error_with_code(
            DiagnosticCode::E6045,
            format!(
                "this step needs data at level `{}`, but `{}` holds data at level `{}` from the \
                 step at line {}. Write `allow_weaker` to let this step read weaker data",
                b.needed.name(),
                b.name,
                b.held.level.name(),
                b.held.from_line
            ),
            Some(at(&b.span)),
        );
    }
}

/// The expressions directly in a statement. The body of a loop is not in it.
fn statement_exprs(s: &Statement) -> Vec<&Expr> {
    match s {
        Statement::LetDecl(l) => vec![&l.expr],
        Statement::Return(r) => r.expr.iter().collect(),
        Statement::ExprStmt(e) => vec![&e.expr],
        Statement::Assign(a) => vec![&a.lhs, &a.rhs],
        Statement::CompoundAssign(a) => vec![&a.lhs, &a.rhs],
        Statement::Assert(a) => vec![&a.expr],
        Statement::ForLoop(l) => std::iter::once(&*l.iterable)
            .chain(l.invariants.iter())
            .collect(),
        Statement::Loop(l) => l.invariants.iter().collect(),
        Statement::Break(_)
        | Statement::Continue(_)
        | Statement::MacroCall(_)
        | Statement::Drop(_)
        | Statement::Error(_) => Vec::new(),
    }
}

/// The expressions directly inside `e`, for an expression that holds no block of statements.
/// It lists what `visit_expr` visits, and it names every kind of expression, so that a new kind
/// cannot hide a step from the walk below.
fn direct_children(e: &Expr) -> Vec<&Expr> {
    match e {
        Expr::Identifier(_)
        | Expr::Number(_)
        | Expr::StringLiteral(_)
        | Expr::TransferPredicate(_)
        | Expr::MemorySpace(_)
        | Expr::Topology(_)
        | Expr::MacroCall(_)
        | Expr::SizeOf(_) => Vec::new(),
        Expr::EnumVariant(v) => v.payload.iter().flatten().collect(),
        Expr::Transfer(t) => vec![&*t.expr],
        Expr::FunctionCall(c) => c.args.iter().collect(),
        Expr::IndirectCall(c) => std::iter::once(&*c.callee).chain(&c.args).collect(),
        Expr::Array(a) => a.elements.iter().collect(),
        Expr::MemberAccess(m) => vec![&*m.base],
        Expr::IndexAccess(i) => vec![&*i.base, &*i.index],
        Expr::MethodCall(m) => std::iter::once(&*m.base).chain(&m.args).collect(),
        Expr::BinaryOp(b) => vec![&*b.lhs, &*b.rhs],
        Expr::RelationalOp(r) => vec![&*r.lhs, &*r.rhs],
        Expr::LogicalOp(l) => vec![&*l.lhs, &*l.rhs],
        Expr::UnaryOp(u) => vec![&*u.expr],
        Expr::Borrow(b) => vec![&*b.expr],
        Expr::Dereference(d) => vec![&*d.expr],
        Expr::StructInit(s) => s.fields.iter().map(|(_, e)| e).collect(),
        Expr::Range(r) => vec![&*r.start, &*r.end],
        Expr::Grad(g) => g.args.iter().collect(),
        Expr::Vjp(v) => v
            .args
            .iter()
            .chain(std::iter::once(&*v.cotangent))
            .collect(),
        Expr::Jvp(j) => j.args.iter().chain(std::iter::once(&*j.tangent)).collect(),
        Expr::VecMacro(v) => v.elements.iter().collect(),
        Expr::AsCast(c) => vec![&*c.expr],
        Expr::Print(p) => p.args.iter().collect(),
        Expr::Println(p) => p.args.iter().collect(),
        Expr::InlineMlir(m) => m
            .inputs
            .iter()
            .map(|(_, e, _)| e)
            .chain(&m.clobbers)
            .collect(),
        // The walk opens these itself, each block in a scope of its own.
        Expr::UnsafeBlock(_)
        | Expr::ComptimeBlock(_)
        | Expr::SpawnOn(_)
        | Expr::TaskBlock(_)
        | Expr::If(_)
        | Expr::Match(_)
        | Expr::Closure(_) => Vec::new(),
    }
}

/// The variables that `e` itself can change: one that it lends with `&mut`, and the value that
/// a method is called on.
fn written_roots(e: &Expr) -> Vec<Symbol> {
    let lent = |args: &[Expr]| -> Vec<Symbol> {
        args.iter()
            .filter_map(|a| match a {
                Expr::Borrow(b) if b.is_mut => root_name(&b.expr),
                _ => None,
            })
            .collect()
    };
    match e {
        Expr::FunctionCall(c) => lent(&c.args),
        Expr::IndirectCall(c) => lent(&c.args),
        Expr::MethodCall(m) => root_name(&m.base)
            .into_iter()
            .chain(lent(&m.args))
            .collect(),
        Expr::Borrow(b) if b.is_mut => root_name(&b.expr).into_iter().collect(),
        _ => Vec::new(),
    }
}

/// Adds the names that a pattern binds to `out`.
fn pattern_names(p: &Pattern, out: &mut Vec<Symbol>) {
    match p {
        Pattern::Identifier(name) => out.push(name.clone()),
        Pattern::EnumVariant(_, _, Some(parts)) => {
            parts.iter().for_each(|q| pattern_names(q, out));
        }
        Pattern::EnumVariant(_, _, None) | Pattern::Wildcard | Pattern::Literal(_) => {}
    }
}

/// The variable that an assignment changes: `x` in `x = ..`, `x.f = ..` and `x[i] = ..`.
fn root_name(e: &Expr) -> Option<Symbol> {
    match e {
        Expr::Identifier(id) => Some(id.name.clone()),
        Expr::MemberAccess(m) => root_name(&m.base),
        Expr::IndexAccess(i) => root_name(&i.base),
        Expr::Dereference(d) => root_name(&d.expr),
        _ => None,
    }
}

/// The step whose body the walk is in.
struct StepCx {
    /// The first scope inside the step.
    scope: usize,
    needed: Option<DataLevel>,
    allow_weaker: bool,
    /// The lowest data that the step reads from outside it.
    lowest_read: Option<Held>,
    /// The variables from outside the step that the step changes.
    writes: Vec<usize>,
    /// The first variable from outside that the step reads below its level.
    below: Option<(Symbol, Held, Span)>,
}

/// A read below the level of a step.
struct Below {
    needed: DataLevel,
    name: Symbol,
    held: Held,
    span: Span,
}

/// A walk of `main` in the order of the source that follows the data from each step. Each
/// variable has the lowest level that any value given to it has had so far. A loop is walked
/// again until no level changes, and the errors are given after the walk, so each one names the
/// lowest level that the data can have.
struct Flow {
    /// The variables in scope, innermost last. Each name maps to an index in `held`.
    scopes: Vec<HashMap<Symbol, usize>>,
    held: Vec<Option<Held>>,
    /// For each block that the walk is in, back to the start of the step that it is in, the
    /// lowest data that the block reads. The value of a block can be any of it.
    blocks: Vec<Option<Held>>,
    step: Option<StepCx>,
    /// The first read below its level in each step, as of the last walk of the step.
    below: BTreeMap<Place, Below>,
}

impl Flow {
    fn declare(&mut self, name: Symbol, level: Option<Held>) {
        self.held.push(level);
        let index = self.held.len() - 1;
        if let Some(scope) = self.scopes.last_mut() {
            scope.insert(name, index);
        }
    }

    /// The scope and the index of the variable that `name` names here.
    fn resolve(&self, name: &Symbol) -> Option<(usize, usize)> {
        self.scopes
            .iter()
            .enumerate()
            .rev()
            .find_map(|(depth, scope)| scope.get(name).map(|&index| (depth, index)))
    }

    /// Each block that the walk is in can give data at `level` as its value.
    fn saw(&mut self, level: Option<Held>) {
        for b in &mut self.blocks {
            *b = lower(*b, level);
        }
    }

    /// The level of the variable `name`. In a step, a variable from outside the step is data
    /// that the step reads.
    fn read(&mut self, name: &Symbol, span: Span) -> Option<Held> {
        let (depth, index) = self.resolve(name)?;
        let held = self.held[index];
        self.saw(held);
        if let (Some(cx), Some(h)) = (self.step.as_mut(), held) {
            if depth < cx.scope {
                cx.lowest_read = lower(cx.lowest_read, Some(h));
                let below = cx.needed.is_some_and(|needed| h.level < needed);
                if below && !cx.allow_weaker && cx.below.is_none() {
                    cx.below = Some((name.clone(), h, span));
                }
            }
        }
        held
    }

    /// Gives the variable `name` a value at `level`. A step that changes a variable from outside
    /// it also gives the variable data at the level of the step, when the step ends.
    fn write(&mut self, name: &Symbol, level: Option<Held>) {
        let Some((depth, index)) = self.resolve(name) else {
            return;
        };
        if let Some(cx) = self.step.as_mut() {
            if depth < cx.scope {
                cx.writes.push(index);
            }
        }
        self.held[index] = lower(self.held[index], level);
    }

    fn walk_stmts(&mut self, stmts: &[Statement], ret: Option<&Expr>) -> Option<Held> {
        self.scopes.push(HashMap::new());
        for s in stmts {
            self.walk_stmt(s);
        }
        let value = ret.and_then(|r| self.eval(r));
        self.scopes.pop();
        value
    }

    /// Walks a block in a scope of its own. Its value is at the lowest level that it reads.
    fn walk_block(&mut self, stmts: &[Statement], ret: Option<&Expr>) -> Option<Held> {
        self.blocks.push(None);
        let value = self.walk_stmts(stmts, ret);
        let read = self.blocks.pop().flatten();
        lower(value, read)
    }

    fn walk_stmt(&mut self, s: &Statement) {
        match s {
            Statement::LetDecl(l) => {
                let level = self.eval(&l.expr);
                self.declare(l.name.clone(), level);
            }
            Statement::Assign(a) => {
                let value = self.eval(&a.rhs);
                // `x[i] = ..` reads `i` and not `x`.
                let place = self.eval_place(&a.lhs);
                self.assign_to(&a.lhs, lower(value, place));
            }
            Statement::CompoundAssign(a) => {
                let value = self.eval(&a.rhs);
                let old = self.eval(&a.lhs);
                self.assign_to(&a.lhs, lower(value, old));
            }
            Statement::ExprStmt(e) => {
                self.eval(&e.expr);
            }
            Statement::Return(r) => {
                if let Some(e) = &r.expr {
                    self.eval(e);
                }
            }
            Statement::Assert(a) => {
                self.eval(&a.expr);
            }
            Statement::ForLoop(l) => {
                let level = self.eval(&l.iterable);
                for e in &l.invariants {
                    self.eval(e);
                }
                let iter = Symbol::from(l.iter.as_str());
                self.until_stable(|flow| {
                    flow.scopes.push(HashMap::new());
                    flow.declare(iter.clone(), level);
                    flow.walk_stmts(&l.body, None);
                    flow.scopes.pop();
                });
            }
            Statement::Loop(l) => {
                for e in &l.invariants {
                    self.eval(e);
                }
                self.until_stable(|flow| {
                    flow.walk_stmts(&l.body, None);
                });
            }
            Statement::Break(_)
            | Statement::Continue(_)
            | Statement::MacroCall(_)
            | Statement::Drop(_)
            | Statement::Error(_) => {}
        }
    }

    fn assign_to(&mut self, lhs: &Expr, level: Option<Held>) {
        if let Some(root) = root_name(lhs) {
            self.write(&root, level);
        }
    }

    /// The data that the place `x[i].f` reads to find where to write: `i`, and not `x`.
    fn eval_place(&mut self, e: &Expr) -> Option<Held> {
        match e {
            Expr::Identifier(_) => None,
            Expr::MemberAccess(m) => self.eval_place(&m.base),
            Expr::IndexAccess(i) => {
                let base = self.eval_place(&i.base);
                lower(base, self.eval(&i.index))
            }
            Expr::Dereference(d) => self.eval_place(&d.expr),
            _ => self.eval(e),
        }
    }

    /// Walks `body` again until the levels of the variables from before it stop changing. A
    /// level only goes down, so this ends.
    fn until_stable(&mut self, mut body: impl FnMut(&mut Self)) {
        loop {
            let before: Vec<Option<Held>> = self.held.clone();
            body(self);
            if self.held[..before.len()] == before[..] {
                return;
            }
        }
    }

    /// The lowest level of the chain data that the value of `e` can hold. Each block in `e` is
    /// walked in a scope of its own, in the order of the source.
    fn eval(&mut self, e: &Expr) -> Option<Held> {
        match e {
            Expr::Identifier(id) => self.read(&id.name, id.span),
            Expr::SpawnOn(s) if s.step.is_some() => self.walk_step(s),
            Expr::SpawnOn(s) => self.walk_block(&s.stmts, s.ret.as_deref()),
            Expr::UnsafeBlock(b) => self.walk_block(&b.stmts, b.ret.as_deref()),
            Expr::TaskBlock(b) => self.walk_block(&b.stmts, b.ret.as_deref()),
            Expr::ComptimeBlock(b) => self.walk_block(&b.stmts, b.ret.as_deref()),
            Expr::If(i) => {
                let cond = self.eval(&i.cond);
                let then = self.walk_block(&i.then_block, None);
                let other = i.else_block.as_ref().and_then(|b| self.walk_block(b, None));
                lower(cond, lower(then, other))
            }
            Expr::Match(m) => {
                let value = self.eval(&m.expr);
                let mut level = value;
                for arm in &m.arms {
                    // A name in the pattern holds a part of the matched value.
                    let mut names = Vec::new();
                    pattern_names(&arm.pattern, &mut names);
                    self.scopes.push(HashMap::new());
                    for name in names {
                        self.declare(name, value);
                    }
                    level = lower(level, self.walk_block(&arm.body, None));
                    self.scopes.pop();
                }
                level
            }
            Expr::Closure(c) => {
                // A parameter holds what a call gives it, and this walk does not follow calls.
                self.scopes.push(HashMap::new());
                for (name, _) in &c.params {
                    self.declare(name.clone(), None);
                }
                let level = self.eval(&c.body);
                self.scopes.pop();
                level
            }
            _ => {
                let mut level = None;
                for x in direct_children(e) {
                    level = lower(level, self.eval(x));
                }
                // A call can write what it reads into a variable that it gets with `&mut`, and a
                // method can change the value that it is called on.
                for root in written_roots(e) {
                    self.write(&root, level);
                }
                level
            }
        }
    }

    /// Walks the body of a step, and gives the level of its result: the level of the step, or
    /// the weaker data that `allow_weaker` let it read.
    fn walk_step(&mut self, s: &SpawnOnExpr) -> Option<Held> {
        let step = s.step.as_ref()?;
        let needed = step.required_level();
        let outer_step = self.step.replace(StepCx {
            scope: self.scopes.len(),
            needed,
            allow_weaker: step.allow_weaker,
            lowest_read: None,
            writes: Vec::new(),
            below: None,
        });
        // What the step reads reaches the blocks outside it only through the result of the step.
        let outer_blocks = std::mem::take(&mut self.blocks);
        self.walk_stmts(&s.stmts, s.ret.as_deref());
        self.blocks = outer_blocks;
        let cx = std::mem::replace(&mut self.step, outer_step).expect("the walk is in this step");

        let mut result = needed.map(|level| Held {
            level,
            from_line: s.span.line,
        });
        if cx.allow_weaker {
            result = lower(result, cx.lowest_read);
        }
        for index in cx.writes {
            self.held[index] = lower(self.held[index], result);
        }
        let key = place(&s.span);
        match (needed, cx.below) {
            (Some(needed), Some((name, held, span))) => {
                self.below.insert(
                    key,
                    Below {
                        needed,
                        name,
                        held,
                        span,
                    },
                );
            }
            _ => {
                self.below.remove(&key);
            }
        }
        self.saw(result);
        result
    }
}

fn at(span: &Span) -> SourceSpan {
    SourceSpan::from_ast_span(span)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_data_levels_have_five_names_lowest_first() {
        let names: Vec<&str> = DataLevel::ALL.iter().map(|l| l.name()).collect();
        assert_eq!(
            names,
            [
                "unchecked",
                "fresh",
                "unfinal",
                "unsettled",
                "final_settled"
            ]
        );
        assert!(DataLevel::ALL.windows(2).all(|w| w[0] < w[1]));
        for level in DataLevel::ALL {
            assert_eq!(DataLevel::from_name(level.name()), Some(level));
        }
        assert_eq!(DataLevel::from_name("settled"), None);
    }

    #[test]
    fn only_a_pivot_has_a_default_level() {
        let step = |kind, level| ChainStep {
            kind,
            level,
            allow_weaker: false,
        };
        assert_eq!(
            step(StepKind::Pivot, None).required_level(),
            Some(DataLevel::FinalSettled)
        );
        assert_eq!(step(StepKind::Undoable, None).required_level(), None);
        assert_eq!(step(StepKind::Retryable, None).required_level(), None);
        assert_eq!(
            step(StepKind::Retryable, Some(DataLevel::Fresh)).required_level(),
            Some(DataLevel::Fresh)
        );
    }

    #[test]
    fn the_lower_of_two_levels_keeps_its_step() {
        let fresh = Some(Held {
            level: DataLevel::Fresh,
            from_line: 3,
        });
        let settled = Some(Held {
            level: DataLevel::FinalSettled,
            from_line: 7,
        });
        let fresh_later = Some(Held {
            level: DataLevel::Fresh,
            from_line: 9,
        });
        assert_eq!(lower(fresh, settled), fresh);
        assert_eq!(lower(settled, fresh), fresh);
        assert_eq!(lower(None, settled), settled);
        assert_eq!(lower(settled, None), settled);
        assert_eq!(lower(None, None), None);
        assert_eq!(lower(fresh, fresh_later), fresh);
    }

    #[test]
    fn chain_ids_are_caip2_ids() {
        for id in [
            "eip155:1",
            "eip155:8453",
            "solana:5eykt4UsFv8P8NJdTREpY1vzqKqZKvdp",
            "bip122:000000000019d6689c085ae165831e93",
            "cosmos:cosmoshub-4",
        ] {
            assert!(crate::arch::is_caip2_chain_id(id), "{id}");
        }
        for id in [
            "base",
            "eip155:",
            ":8453",
            "EIP155:8453",
            "ab:1",
            "namespace:1",
            "eip155:8453:1",
            "solana:5eykt4UsFv8P8NJdTREpY1vzqKqZKvdpX",
        ] {
            assert!(!crate::arch::is_caip2_chain_id(id), "{id}");
        }
    }
}
