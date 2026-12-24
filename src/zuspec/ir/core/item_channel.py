"""Elastic channels between the instances of an elaborated component.

An ``ItemChannel`` says who puts items in, who takes them out, and how many
items it holds. The storage is in up to three places, kept apart because a
model that is exact in time needs to know where an item is:

- a buffer at the put end (``put_buf`` items): filled by the producer's
  ``put``/``load``, emptied by the handshake;
- ``slots`` one-item registers in a row between the two handshakes. A slot
  takes an item in the same cycle it gives one away;
- a buffer at the get end (``get_buf`` items): filled by the handshake,
  emptied by the consumer's ``get``/``pop``. It takes no item while full.

An item moves from one place to the next on a clock edge. An end at the pins
has no buffer.

``DataTypeChannel`` is the type of a channel object in a model, with a depth
only; ``ChannelSignature`` describes one block's side of a channel.
"""
from __future__ import annotations
import dataclasses as dc
from typing import Dict, Optional

from .base import Base
from .data_type import DataType


@dc.dataclass(kw_only=True)
class ChannelEnd(Base):
    """One end of a channel: port ``port`` of instance ``inst``, or the pins
    of the component itself (``inst`` is None), where ``pins`` is the name of
    the pin for each role: ``valid``, ``ready``, ``data``.

    ``idle``: the instance has the port but does nothing with it: a producer
    that never puts an item in, or a consumer that never takes one out."""
    inst: Optional[str] = dc.field(default=None)
    port: Optional[str] = dc.field(default=None)
    pins: Dict[str, str] = dc.field(default_factory=dict)
    idle: bool = dc.field(default=False)

    @property
    def is_pins(self) -> bool:
        return self.inst is None


@dc.dataclass(kw_only=True)
class ItemChannel(Base):
    """A channel of ``item_type`` items; see the module's description."""
    name: str = dc.field()
    item_type: DataType = dc.field()
    producer: ChannelEnd = dc.field()
    consumer: ChannelEnd = dc.field()
    put_buf: int = dc.field(default=0)
    get_buf: int = dc.field(default=0)
    slots: int = dc.field(default=0)

    @property
    def capacity(self) -> int:
        """Items the channel holds when the consumer takes none. 0: an item
        goes from producer to consumer in one handshake."""
        return self.put_buf + self.slots + self.get_buf
