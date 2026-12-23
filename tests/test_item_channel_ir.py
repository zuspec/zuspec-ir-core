"""ItemChannel: what a channel between two instances holds."""
import pytest

import zuspec.ir.core as ir
from zuspec.ir.core.deserializer import IRDeserializer
from zuspec.ir.core.serializer import IRSerializer


def _chan(**kw):
    return ir.ItemChannel(
        name="cmd", item_type=ir.DataTypeInt(bits=8, signed=False),
        producer=ir.ChannelEnd(inst="a", port="cmd"),
        consumer=ir.ChannelEnd(inst="d", port="cmd"), **kw)


@pytest.mark.parametrize("kw,cap", [
    ({}, 0), ({"put_buf": 1}, 1), ({"get_buf": 2}, 2), ({"slots": 1}, 1),
    ({"put_buf": 2, "slots": 3, "get_buf": 4}, 9)])
def test_capacity_is_all_the_storage(kw, cap):
    assert _chan(**kw).capacity == cap


def test_an_end_is_an_instance_port_or_pins():
    pins = {"valid": "d_v", "ready": "d_r", "data": "d_d"}
    assert ir.ChannelEnd(pins=pins).is_pins
    assert not ir.ChannelEnd(inst="a", port="cmd").is_pins


def test_both_ends_are_required():
    with pytest.raises(TypeError):
        ir.ItemChannel(name="c", item_type=ir.DataTypeInt(bits=1, signed=False),
                       producer=ir.ChannelEnd(inst="a", port="p"))


def test_round_trip_in_a_component():
    ch = _chan(put_buf=1, slots=1, get_buf=1)
    out = ir.ItemChannel(
        name="axis", item_type=ir.DataTypeRef(ref_name="p::beat_t"),
        producer=ir.ChannelEnd(inst="d", port="axis"),
        consumer=ir.ChannelEnd(pins={"valid": "v", "ready": "r", "data": "d"}), put_buf=1)
    top = ir.DataTypeComponent(name="top", super=None, fields=[], item_channels=[ch, out])
    ctxt = ir.Context(type_m={"top": top})
    d = IRDeserializer()
    d.auto_register(ir)
    back, _ = d.deserialize(IRSerializer().serialize(ctxt, None))
    assert back.type_m == ctxt.type_m
    assert back.type_m["top"].item_channels[0].capacity == 3
    assert ir.DataTypeComponent(name="c", super=None, fields=[]).item_channels == []
