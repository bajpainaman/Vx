# Steps on chains

*How a Vx program declares a chain, runs steps on it, and what the compiler checks about those
steps.*

Related: [`syntax.md`](syntax.md) (topologies), [`grammar.md`](grammar.md) (the productions),
and [`hosts_and_machines.md`](hosts_and_machines.md) (machine files).

**Status.** The compiler checks a program with steps on chains, and stops there: no code
generator makes code for a chain yet. `vxc --print-ast program.vx` runs the checks. A compile that
would generate code stops with an error that names the first step.

______________________________________________________________________

## Declare a chain

A chain is a topology with a `chain:` field. The field gives the CAIP-2 id of the chain:

```vx
Memory BASE {
  scope: device
}
Topology Base {
  memory: Memory::BASE, chain: "eip155:8453"
}

Memory SOLANA {
  scope: device
}
Topology Solana {
  memory: Memory::SOLANA, chain: "solana:5eykt4UsFv8P8NJdTREpY1vzqKqZKvdp"
}

fn main() -> i32 {
  return 0;
}
```

The declaration can be in the program or in a machine file that `--machine` loads. A CAIP-2 id
is a namespace of 3 to 8 lowercase letters, digits or `-`, a colon, and a reference of 1 to 32
letters, digits, `-` or `_`. The parser refuses any other value.

The memory of a chain is the state of the chain. A step reads and writes it, and no `transfer`
from the host reaches it, so the compiler does not give warning W1026 for it.

## Run a step

Code runs on a chain only as a step:

```text
spawn on(Chain::Base) <kind> [level(<data level>)] [allow_weaker] { <statements> }
```

The kind is one of these:

- `undoable`: a later failure can undo the step.
- `pivot`: the step cannot be undone. After it, the saga only goes forward.
- `retryable`: the step runs again until it succeeds.

`level(..)` gives the lowest data level that the step reads. `allow_weaker` lets the step read
data below that level. The two come in any order, each at most once.

A `spawn on(Topology::Base)` on a chain is error E6043, and so is a step on a topology that is
not a chain.

## A saga

A program with steps on chains is a saga: undoable steps, then one pivot, then retryable steps.
The compiler refuses a program (error E6044) when:

1. It runs steps on two or more chains, and no step is the pivot.
1. It has more than one pivot.
1. A `retryable` step comes before the pivot, or an `undoable` step comes after it.
1. The pivot is in a loop, so it can run more than once.
1. It has no pivot, and an `undoable` step can run after a `retryable` step, also on the next
   pass of a loop.
1. A step is in a function other than `main`, or in a closure, a task or another `spawn`.

Two topologies with the same `chain:` id are one chain. A program on one chain needs no pivot.

Every step is in `main`, outside closures and tasks, so the compiler can see the order of all the
steps in one function.

## Data levels

A data level says how settled the data from a chain is. The levels, lowest first:

| Level | The data is |
| --- | --- |
| `unchecked` | seen, but not checked |
| `fresh` | at the head of the chain, where a block can still change |
| `unfinal` | in a checked block that is not final |
| `unsettled` | final on its chain, but the runtime that runs the saga has not settled it yet |
| `final_settled` | final on its chain and settled by the runtime that runs the saga |

The runtime that runs a saga checks the level of the data again when it runs each step.

The compiler refuses a program (error E6045) when:

1. An `undoable` or a `retryable` step gives no `level(..)`.
1. A pivot gives a level below `final_settled` and no `allow_weaker`. A pivot cannot be undone,
   so with no `level(..)` it reads `final_settled` data.
1. A step reads data below its level and has no `allow_weaker`.

`allow_weaker` has no lowest level. The result of a step with `allow_weaker` can be at the lowest
level of the data that the step reads.

### Where data from a chain goes

The result of a step is data at the level of the step. The compiler follows that data through
`main`:

- A value made from data at several levels is at the lowest of them: `quote + 1` is at the level
  of `quote`.
- A variable has the lowest level of all the values that the program gives it. The compiler
  checks a loop again until no level changes, so a value from a later pass counts too.
- A variable that a step changes holds data at the level of the step.
- A variable that a call gets with `&mut`, and the variable before the `.` of a method call, can
  hold the data of the call.
- The value of a block, an `if` or a `match` is at the lowest level of the data that it reads. A
  name in a `match` pattern holds the level of the matched value.

A step reads or changes a `let mut` variable of `main` only when its chain can see the memory of
that variable, as with any topology: `visible: [Memory::BASE, Memory::CPU_DRAM]`.

The compiler does not follow data through a reference to another variable, through the body of a
function that `main` calls, or into a closure parameter. The runtime check of each step covers
those cases.

## An example

```vx
Memory BASE {
  scope: device
}
Topology Base {
  memory: Memory::BASE, chain: "eip155:8453"
}

Memory SOLANA {
  scope: device
}
Topology Solana {
  memory: Memory::SOLANA, chain: "solana:5eykt4UsFv8P8NJdTREpY1vzqKqZKvdp"
}

fn main() -> i32 {
  let price = spawn on(Chain::Base) undoable level(final_settled) {
    let settled : u64 = 100;
    settled
  };
  let quote = spawn on(Chain::Base) undoable level(fresh) {
    let head : u64 = 101;
    head
  };
  spawn on(Chain::Solana) pivot {
    let paid : u64 = price;
  }
  spawn on(Chain::Base) retryable level(fresh) {
    let seen : u64 = quote;
  }
  return 0;
}
```

The compiler accepts this program. If the pivot read `quote`, which is `fresh`, the compiler would
refuse it with error E6045, unless the pivot said `allow_weaker`.

## Not yet

- Code generation for a step. The compiler checks a saga, and stops before it generates code.
- A minimum verification class for each step, next to its data level.
- Inline Solidity and inline Rust in a step.
- A machine file in `fleet/` that declares chains. A program declares its chains itself, or loads
  a file of its own with `--machine`.
