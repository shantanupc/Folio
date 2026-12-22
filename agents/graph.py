"""Conditional workflow topology. Node implementations are bound to one question."""

from langgraph.graph import END, START, StateGraph

from agents.state import AgentState

ROUTES = {
    "analyze": ["plan", "retrieve", "final"],
    "plan": ["select"],
    "select": ["retrieve"],
    "retrieve": ["evaluate", "final"],
    "evaluate": ["rewrite", "replan", "generate", "final"],
    "rewrite": ["replan", "select", "generate", "final"],
    "replan": ["select"],
    "generate": ["verify", "validate", "final"],
    "verify": ["generate", "rewrite", "validate", "final"],
    "validate": ["final"],
}


def build_graph(nodes):
    graph = StateGraph(AgentState)
    for name in [*ROUTES, "final"]:
        graph.add_node(name, nodes[name])
    graph.add_edge(START, "analyze")
    for name, targets in ROUTES.items():
        graph.add_conditional_edges(
            name, lambda state: state["route"], {dest: dest for dest in [*targets, "final"]}
        )
    graph.add_edge("final", END)
    return graph.compile()
