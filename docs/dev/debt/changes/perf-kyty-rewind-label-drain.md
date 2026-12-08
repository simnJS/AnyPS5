# kyty

## add Functional

- [REWIND without the label drain](../../../core/kyty/graphics/guest_gpu/graphicsRun.cpp) (kyty) - a `REWIND` whose valid bit is set passes without waiting for the pending label once the label write is recorded, every earlier operation whose guest writes are not tracked has been recorded, and nothing pending or GPU-written overlaps the packets the command processor reads next. The device-address check, the parent-buffer range check and the `REWIND` part of the fetch check on a new submission's first buffer have no test yet. Closes when: each of them has a regression test.
