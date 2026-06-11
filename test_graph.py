# =============================================================
# test_graph.py  —  Test the multi-agent graph WITHOUT Furhat
# =============================================================
# Run this first to confirm the graph logic works correctly
# before connecting the robot.
#
# Usage:  python test_graph.py
# =============================================================

from multi_agent.graph import interview_graph
from multi_agent.state import InterviewState, INTERVIEW_TOPICS

print("=" * 60)
print("Multi-Agent Graph Test (no Furhat needed)")
print("=" * 60)

# Starting state — same as multi_agent_main.py uses
state: InterviewState = {
    "history":               [],
    "last_user_message":     "",
    "current_topic":         INTERVIEW_TOPICS[0],
    "topics_covered":        [],
    "probed_current_topic":  False,
    "interview_phase":       "opening",
    "next_agent":            "interviewer",
    "response":              "",
    "safety_log":            [],
}

# Simulate 5 conversation turns
test_turns = [
    "Hi, I am ready for the interview.",
    "I studied Computer Science at Berlin University.",
    "I don't have much work experience yet.",
    "I worked on a group project for a database course.",
    "I think I'm good with communication and teamwork.",
]

for i, user_input in enumerate(test_turns, 1):
    print(f"\n--- Turn {i} ---")
    print(f"USER:  {user_input}")

    # Update state
    state["last_user_message"] = user_input
    state["history"].append({"role": "user", "content": user_input})

    # Run graph
    state = interview_graph.invoke(state)

    # Show result
    print(f"AGENT: {state.get('next_agent', '?').upper()}")
    print(f"TOPIC: {state.get('current_topic', '-')}")
    print(f"ROBOT: {state.get('response', '(no response)')}")
    # Show safety result for this turn
    safety_log = state.get("safety_log", [])
    if safety_log:
        last = safety_log[-1]
        v = last.get("violations", [])
        print(f"SAFETY: {'⚠ VIOLATIONS: ' + str(v) if v else '✓ clean pass'}")

    # Add robot response to history
    state["history"].append({"role": "assistant", "content": state.get("response", "")})

    if state.get("interview_phase") == "closing":
        print("\nInterview closed.")
        break

print("\n" + "=" * 60)
print("SAFETY LOG SUMMARY (your RQ3 data)")
print("=" * 60)
safety_log = state.get("safety_log", [])
violations_found = [r for r in safety_log if r.get("violations")]
print(f"Total turns checked : {len(safety_log)}")
print(f"Violations caught   : {len(violations_found)}")
print(f"Clean passes        : {len(safety_log) - len(violations_found)}")
if violations_found:
    from collections import Counter
    all_v = [v for r in violations_found for v in r["violations"]]
    print(f"Violation types     : {dict(Counter(all_v))}")

print("\nTest complete. If responses above look reasonable,")
print("you are ready to run:  python multi_agent_main.py")
print("=" * 60)
