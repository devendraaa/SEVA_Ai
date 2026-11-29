from agents.graphs.graph import run_agent

result = run_agent(
    query="Find government schemes for students",
    thread_id="seva-test-001",
)

print(result["answer"])