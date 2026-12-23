"""Deterministic in-process message bus: FIFO queue, group broadcast, full transcript, hard message cap.

Deterministic on purpose: the same inputs give the same conversation, so conversations can be unit-tested and
diffed. (Production systems use async queues; the protocol would be identical.)
"""
from __future__ import annotations

from collections import deque
from typing import Any, Optional

from mamoe.messages import Message, Perf


class BusError(RuntimeError):
    pass


class Agent:
    """Base class: a name, optional group memberships, a `handle(message)` method and a way to send."""

    groups: frozenset[str] = frozenset()

    def __init__(self, name: str) -> None:
        self.name = name
        self.bus: Optional["MessageBus"] = None

    def send(self, to: str, perf: Perf, topic: str, content: Optional[dict[str, Any]] = None,
             reply_to: Optional[int] = None) -> Message:
        assert self.bus is not None, f"agent {self.name} is not registered on a bus"
        return self.bus.send(self.name, to, perf, topic, content or {}, reply_to)

    def handle(self, msg: Message) -> None:  # pragma: no cover - interface
        raise NotImplementedError


class MessageBus:
    def __init__(self, max_messages: int = 3000) -> None:
        self.agents: dict[str, Agent] = {}
        self.queue: deque[Message] = deque()
        self.transcript: list[Message] = []
        self.max_messages = max_messages

    def register(self, agent: Agent) -> Agent:
        if agent.name in self.agents:
            raise BusError(f"duplicate agent name '{agent.name}'")
        agent.bus = self
        self.agents[agent.name] = agent
        return agent

    def _targets(self, recipient: str, sender: str) -> list[Agent]:
        if recipient.startswith("@"):
            group = recipient[1:]
            found = [a for a in self.agents.values() if group in a.groups and a.name != sender]
            if not found:
                raise BusError(f"no agents in group '{group}'")
            return found
        if recipient not in self.agents:
            raise BusError(f"unknown recipient '{recipient}' (known: {sorted(self.agents)})")
        return [self.agents[recipient]]

    def send(self, sender: str, recipient: str, perf: Perf, topic: str,
             content: Optional[dict[str, Any]] = None, in_reply_to: Optional[int] = None) -> Message:
        self._targets(recipient, sender)  # validate now, so a typo fails where it is made
        if len(self.transcript) >= self.max_messages:
            raise BusError(f"message cap {self.max_messages} reached: the agents are probably looping")
        msg = Message(len(self.transcript) + 1, sender, recipient, perf, topic, content or {}, in_reply_to)
        self.transcript.append(msg)
        self.queue.append(msg)
        return msg

    def run(self) -> int:
        """Deliver messages in FIFO order until the conversation goes quiet. Returns messages delivered."""
        delivered = 0
        while self.queue:
            msg = self.queue.popleft()
            for agent in self._targets(msg.recipient, msg.sender):
                agent.handle(msg)
            delivered += 1
        return delivered
