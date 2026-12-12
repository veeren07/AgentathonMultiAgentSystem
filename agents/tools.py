"""Domain-specialized tools for Technology Languages & Frameworks agents."""

from __future__ import annotations

import ast
from langchain_core.tools import tool

PARADIGM_BRIDGES: dict[tuple[str, str], str] = {
    ("python", "rust"): (
        "Python -> Rust mental-model map:\n"
        "- Memory: Python reference counting + GC -> Rust compile-time ownership, move semantics, and borrowing (&T, &mut T).\n"
        "- Null & Errors: None / try-except -> Option<T> and Result<T, E> with ? propagation.\n"
        "- Polymorphism: Duck typing / ABCs -> Traits (static dispatch via generics, dynamic via dyn Trait).\n"
        "- Async: asyncio event loop -> zero-cost Future state machines driven by Tokio runtime.\n"
        "- Tooling: pip/uv + pyproject.toml -> cargo + Cargo.toml + clippy."
    ),
    ("python", "go"): (
        "Python -> Go mental-model map:\n"
        "- Concurrency: asyncio / GIL threads -> lightweight goroutines + typed channels + sync primitives.\n"
        "- Errors: Exceptions -> explicit (value, err) multiple returns checked at call site.\n"
        "- Typing: Runtime duck typing / hints -> static structural interfaces satisfied implicitly.\n"
        "- Classes: Python classes/inheritance -> structs + methods + composition (no inheritance)."
    ),
    ("python", "langgraph"): (
        "Plain Python -> LangGraph mental-model map:\n"
        "- Control flow: Imperative loops/if-else -> explicit StateGraph nodes + conditional edges.\n"
        "- Shared data: Mutating globals/dicts -> TypedDict state with Annotated reducers (e.g. operator.add).\n"
        "- Parallelism: ThreadPoolExecutor / asyncio.gather -> Send(node, packet) dynamic fan-out.\n"
        "- Reliability: Unparsed LLM text -> model.with_structured_output(PydanticModel) decision steps."
    ),
    ("react", "nextjs"): (
        "React SPA -> Next.js App Router mental-model map:\n"
        "- Rendering: Client-only bundle -> React Server Components (RSC) by default; opt into 'use client' at leaf leaves.\n"
        "- Routing: react-router config -> file-system conventions (page.tsx, layout.tsx, loading.tsx, error.tsx).\n"
        "- Data fetching: useEffect + fetch -> async Server Components + fetch caching / revalidateTag.\n"
        "- Mutations: Client REST POST -> Server Actions ('use server') with progressive enhancement."
    ),
    ("javascript", "typescript"): (
        "JavaScript -> TypeScript mental-model map:\n"
        "- Runtime freedom -> Structural compile-time type system (erased at runtime).\n"
        "- Dynamic objects -> interfaces, type aliases, discriminated unions (kind: 'a' | 'b'), and type narrowing.\n"
        "- Unsafe any -> unknown + type guards (typeof, in, custom predicates) + satisfies operator."
    ),
    ("numpy", "pytorch"): (
        "NumPy -> PyTorch mental-model map:\n"
        "- Arrays: CPU ndarray -> torch.Tensor supporting CPU/GPU (.to(device)) and Autograd tracking.\n"
        "- Derivatives: Manual formulas -> dynamic computation graph via requires_grad=True and loss.backward().\n"
        "- Models: Plain functions -> nn.Module subclasses with learnable nn.Parameter and state_dict()."
    ),
    ("django", "fastapi"): (
        "Django -> FastAPI mental-model map:\n"
        "- Request lifecycle: Sync WSGI views + DRF serializers -> Async ASGI path operations + Pydantic v2 models.\n"
        "- Shared logic: Middleware / mixins -> Explicit Depends() dependency injection tree.\n"
        "- Docs: Manual drf-spectacular setup -> Automatic OpenAPI 3.1 schema and /docs from type annotations."
    ),
}

FRAMEWORK_REFERENCES: dict[str, str] = {
    "rust": (
        "Rust core primitives: Ownership rules (one owner, many immutable refs OR one mutable ref), "
        "Pattern matching (match, if let), Iterators (zero-cost .iter().map().filter().collect()), "
        "Enums as tagged unions, Cargo workspaces, serde for JSON, tokio + axum for async services."
    ),
    "langgraph": (
        "LangGraph 1.x primitives: StateGraph(StateSchema), START/END, add_node, add_edge, "
        "add_conditional_edges, Send(target_node, payload) for dynamic map-reduce fan-out, "
        "Annotated[list, operator.add] reducers, MemorySaver/checkpointers for human-in-the-loop."
    ),
    "nextjs": (
        "Next.js App Router primitives: app/layout.tsx & app/page.tsx (Server Components by default), "
        "'use client' directive for hooks/browser APIs, next/navigation, Route Handlers (route.ts), "
        "Server Actions ('use server'), Metadata API, Suspense streaming boundaries."
    ),
    "fastapi": (
        "FastAPI primitives: @app.get/@app.post async def handlers, Pydantic BaseModel request/response schemas, "
        "Annotated[T, Depends(...)] for DI, HTTPException, lifespan async context manager, BackgroundTasks, TestClient."
    ),
    "pytorch": (
        "PyTorch primitives: torch.Tensor(device, dtype), autograd (loss.backward(), optimizer.zero_grad()), "
        "nn.Module (forward), Dataset & DataLoader(batch_size, shuffle), model.train() vs model.eval() + torch.no_grad()."
    ),
    "typescript": (
        "TypeScript 5.x primitives: strict mode (strictNullChecks, noImplicitAny), discriminated unions, "
        "generics with constraints (<T extends Base>), utility types (Partial, Pick, Omit, Record), satisfies, zod runtime validation."
    ),
    "go": (
        "Go primitives: packages & go.mod, slices/maps, interfaces (implicit satisfaction), error wrapping (fmt.Errorf('%w', err)), "
        "goroutines, buffered/unbuffered channels, select, context.Context cancellation propagation."
    ),
    "python": (
        "Modern Python (3.11+) primitives: type hints (Self, Literal, TypedDict, Protocol), dataclasses & Pydantic v2, "
        "context managers, generators/iterators, asyncio TaskGroup, pathlib, uv/venv packaging."
    ),
}

ANTI_PATTERNS: dict[str, str] = {
    "rust": (
        "Rust traps: (1) Calling .clone() everywhere instead of borrowing (&str, &[T]) or restructuring ownership; "
        "(2) Holding a MutexGuard across an .await point (deadlock / non-Send future); "
        "(3) Using .unwrap() in production paths instead of ? or explicit match."
    ),
    "langgraph": (
        "LangGraph traps: (1) Mutating state['items'].append(...) in place instead of returning partial state dicts with Annotated[list, operator.add]; "
        "(2) Expecting a Send() worker to see the full parent state — Send workers only receive their explicit payload; "
        "(3) Unbounded supervisor/reflection loops without a max_revisions guard; "
        "(4) Using default function_calling structured output on models that drop tool calls instead of strict json_schema."
    ),
    "nextjs": (
        "Next.js traps: (1) Putting 'use client' in root layout or top-level pages, bloating the client JS bundle; "
        "(2) Fetching your own Route Handler from a Server Component instead of calling the server data function directly; "
        "(3) Passing non-serializable functions or class instances from Server to Client Components."
    ),
    "fastapi": (
        "FastAPI traps: (1) Calling blocking I/O (requests.get, time.sleep, sync DB driver) inside async def routes — freezes the event loop; "
        "(2) Creating DB sessions at module import instead of per-request yield Depends(); "
        "(3) Returning ORM objects with lazy-loaded relationships without response_model serialization."
    ),
    "pytorch": (
        "PyTorch traps: (1) Forgetting optimizer.zero_grad() before loss.backward(), silently accumulating gradients; "
        "(2) Omitting model.eval() and with torch.no_grad(): during validation/inference (breaks Dropout/BatchNorm & leaks VRAM); "
        "(3) Mixing tensors across cpu and cuda devices."
    ),
    "typescript": (
        "TypeScript traps: (1) Escaping with 'as any' instead of narrowing unknown values; "
        "(2) Assuming TypeScript types exist at runtime for API JSON payloads (use Zod/Pydantic validation at boundaries); "
        "(3) Using enums where union string literals or 'as const' objects are simpler and tree-shakeable."
    ),
    "go": (
        "Go traps: (1) Ignoring errors with _ or missing context.Context cancellation inside goroutines (goroutine leaks); "
        "(2) Returning concrete structs from constructors when consumer-side small interfaces are idiomatic; "
        "(3) Writing to a map concurrently without sync.RWMutex or sync.Map."
    ),
    "python": (
        "Python traps: (1) Mutable default arguments (def f(items=[]):); "
        "(2) Catching bare Exception silently without context; "
        "(3) Blocking the asyncio event loop with synchronous calls."
    ),
}


def _match_key(query: str, keys: list[str]) -> str | None:
    q = query.lower()
    for key in keys:
        if key in q:
            return key
    return None


@tool
def lookup_paradigm_bridge(source_stack: str, target_tech: str) -> str:
    """Look up mental-model mappings from a learner's existing stack to a target language or framework."""
    src = source_stack.lower()
    tgt = target_tech.lower()
    for (k_src, k_tgt), bridge in PARADIGM_BRIDGES.items():
        if k_src in src and k_tgt in tgt:
            return bridge
    return (
        f"General paradigm bridge ({source_stack} -> {target_tech}):\n"
        "- Compare execution & memory model (runtime GC vs compile-time ownership, sync vs async event loop).\n"
        "- Compare type system & contract enforcement (dynamic/duck vs static structural/nominal).\n"
        "- Compare error propagation (exceptions vs explicit Result/error values) and dependency tooling."
    )


@tool
def lookup_framework_reference(tech: str) -> str:
    """Look up verified core primitives and idiomatic patterns for a language or framework."""
    matched = _match_key(tech, list(FRAMEWORK_REFERENCES.keys()))
    if matched:
        return FRAMEWORK_REFERENCES[matched]
    return (
        f"Core learning dimensions for {tech}: idiomatic project layout, primary runtime primitives, "
        "type/data validation layer, error handling pattern, and standard testing/build tooling."
    )


@tool
def lookup_anti_patterns(tech: str) -> str:
    """Look up common learner mistakes, traps, and production anti-patterns for a technology."""
    matched = _match_key(tech, list(ANTI_PATTERNS.keys()))
    if matched:
        return ANTI_PATTERNS[matched]
    return (
        f"Common traps when learning {tech}: fighting idiomatic patterns by writing code in your previous "
        "language's style, skipping boundary validation, and ignoring concurrency/lifecycle cleanup."
    )


@tool
def verify_python_syntax(code: str) -> str:
    """Validate Python code syntax using ast.parse before including it in a hands-on lab."""
    try:
        tree = ast.parse(code)
        defs = [
            node.name
            for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        ]
        summary = ", ".join(defs[:8]) if defs else "top-level statements"
        return f"SYNTAX OK: valid Python AST ({summary})."
    except SyntaxError as exc:
        return f"SYNTAX ERROR at line {exc.lineno}, offset {exc.offset}: {exc.msg}"
