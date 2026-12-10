# Python Tips for AI Engineering

## Async gotchas
- `time.sleep()` blocks the event loop — always use `await asyncio.sleep()`
- `async def` without `await` returns a coroutine object — body never runs
- `asyncio.gather` returns in INPUT ORDER, not completion order
- Use `asyncio.gather(return_exceptions=True)` for partial failure handling
- CPU-bound work: `loop.run_in_executor(None, fn)` to avoid blocking

## Pydantic
- Validates STRUCTURE, not business logic — `12.0` might mean 1200%
- Use `model.model_dump()` not `dict(model)` in Pydantic v2
- `with_structured_output(schema)` forces LLM to output valid JSON

## FastAPI
- Use `lifespan` context manager for startup/shutdown (not `@on_event`)
- `StreamingResponse` with async generator for SSE token streaming
- Dependency injection with `Depends()` for auth context propagation

## Money
- Always use `Decimal`, never `float`, for financial calculations
- `float` has binary rounding errors: 0.1 + 0.2 != 0.3
