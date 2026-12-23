"""Messages = the ONLY way agents talk to each other (FIPA-ACL-like performatives).

Control flow lives in messages; shared DATA lives on the blackboard (blackboard.py). Keeping the two apart is
the classic blackboard + message-passing split: messages say WHAT is happening, the board stores WHAT is known.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional


class Perf(str, Enum):
    """Performative = the speech-act type of a message."""

    TASK = "TASK"          # user/system -> coordinator: here is the work
    REQUEST = "REQUEST"    # ask an agent to do something (route a job, review a region)
    CFP = "CFP"            # call for proposals (Contract Net): "who can answer this job?"
    BID = "BID"            # expert -> router: "I can, competence=.., cost=.. ms"
    AWARD = "AWARD"        # router -> chosen expert: "you got the job"
    EXPECT = "EXPECT"      # router -> moderator: "wait for claims from these experts, with these trust weights"
    INFORM = "INFORM"      # an expert's opening claim, or a status notice
    DEBATE = "DEBATE"      # moderator -> debaters: "the floor is open for round r, candidates are ..."
    STANCE = "STANCE"      # debater -> debater (PEER TO PEER): "here is how I weigh the candidates by MY knowledge, and why"
    POSITION = "POSITION"  # debater -> moderator: end-of-round position: HOLD / CONCEDE + revised belief
    DECISION = "DECISION"  # moderator -> coordinator: final result for one (region, aspect)
    FEEDBACK = "FEEDBACK"  # moderator -> router: how well each expert agreed with the decision (gate learning)
    DONE = "DONE"          # critic -> coordinator: region reviewed


@dataclass
class Message:
    id: int
    sender: str
    recipient: str  # agent name, or "@group" for every member of a group (e.g. "@experts")
    perf: Perf
    topic: str
    content: dict[str, Any] = field(default_factory=dict)
    in_reply_to: Optional[int] = None
