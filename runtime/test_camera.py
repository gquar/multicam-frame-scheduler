from camera import message


def test_the_message_is_the_same_as_in_cpp():
    """tests/net_test.cpp expects the same bytes from the same picture."""
    header = b"MFS1" + bytes([0, 0, 0, 3]) + bytes([0, 0, 0, 0, 0, 0, 0x05, 0xDC, 0, 0, 0, 1])
    assert message(3, 1.5, b"\xaa") == header + b"\xaa"
