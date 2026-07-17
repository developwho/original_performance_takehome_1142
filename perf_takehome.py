"""
# Anthropic's Original Performance Engineering Take-home (Release version)

Copyright Anthropic PBC 2026. Permission is granted to modify and use, but not
to publish or redistribute your solutions so it's hard to find spoilers.

# Task

- Optimize the kernel (in KernelBuilder.build_kernel) as much as possible in the
  available time, as measured by test_kernel_cycles on a frozen separate copy
  of the simulator.

Validate your results using `python tests/submission_tests.py` without modifying
anything in the tests/ folder.

We recommend you look through problem.py next.
"""

import heapq
import random
import unittest

from problem import (
    Engine,
    DebugInfo,
    SLOT_LIMITS,
    VLEN,
    N_CORES,
    SCRATCH_SIZE,
    Machine,
    Tree,
    Input,
    HASH_STAGES,
    reference_kernel,
    build_mem_image,
    reference_kernel2,
)


class KernelBuilder:
    def __init__(self):
        self.instrs = []
        self.scratch = {}
        self.scratch_debug = {}
        self.scratch_ptr = 0
        self.const_map = {}

    def debug_info(self):
        return DebugInfo(scratch_map=self.scratch_debug)

    def build(self, slots: list[tuple[Engine, tuple]], vliw: bool = False):
        # Simple slot packing that just uses one slot per instruction bundle
        instrs = []
        for engine, slot in slots:
            instrs.append({engine: [slot]})
        return instrs

    def add(self, engine, slot):
        self.instrs.append({engine: [slot]})

    def add_bundle(self, **engines):
        bundle = {}
        for engine, slots in engines.items():
            if slots:
                bundle[engine] = slots
        if bundle:
            self.instrs.append(bundle)

    def emit_packed(self, engine, slots):
        limit = SLOT_LIMITS[engine]
        for i in range(0, len(slots), limit):
            self.add_bundle(**{engine: slots[i : i + limit]})

    def alloc_scratch(self, name=None, length=1):
        addr = self.scratch_ptr
        if name is not None:
            self.scratch[name] = addr
            self.scratch_debug[addr] = (name, length)
        self.scratch_ptr += length
        assert self.scratch_ptr <= SCRATCH_SIZE, "Out of scratch space"
        return addr

    def scratch_const(self, val, name=None):
        if val not in self.const_map:
            addr = self.alloc_scratch(name)
            self.add("load", ("const", addr, val))
            self.const_map[val] = addr
        return self.const_map[val]

    def alloc_vec(self, name):
        return self.alloc_scratch(name, VLEN)

    def build_hash(self, val_hash_addr, tmp1, tmp2, round, i):
        slots = []

        for hi, (op1, val1, op2, op3, val3) in enumerate(HASH_STAGES):
            slots.append(("alu", (op1, tmp1, val_hash_addr, self.scratch_const(val1))))
            slots.append(("alu", (op3, tmp2, val_hash_addr, self.scratch_const(val3))))
            slots.append(("alu", (op2, val_hash_addr, tmp1, tmp2)))
            slots.append(("debug", ("compare", val_hash_addr, (round, i, "hash_stage", hi))))

        return slots

    def schedule_ops(self, ops):
        succs = [[] for _ in ops]
        indegree = [0] * len(ops)
        for i, op in enumerate(ops):
            indegree[i] = len(op["deps"])
            for dep in op["deps"]:
                succs[dep].append(i)

        rev_depth = [0] * len(ops)
        for i in range(len(ops) - 1, -1, -1):
            rev_depth[i] = 1 + max((rev_depth[s] for s in succs[i]), default=0)

        fwd_depth = [0] * len(ops)
        for i in range(len(ops)):
            for dep in ops[i]["deps"]:
                fwd_depth[i] = max(fwd_depth[i], fwd_depth[dep] + 1)

        max_chain = max(fwd_depth[i] + rev_depth[i] for i in range(len(ops)))
        slack = [max_chain - fwd_depth[i] - rev_depth[i] for i in range(len(ops))]

        engine_bias = {
            "alu": -69,
            "valu": 150,
            "load": 600,
            "store": -40,
            "flow": -256,
        }

        def score(op_id):
            return (
                -slack[op_id] * 47889
                + rev_depth[op_id] * 20550
                + fwd_depth[op_id] * 20105
                + ((op_id + 130) % 484) * -12
                + engine_bias[ops[op_id]["engine"]]
            )

        ready_cycle = [0] * len(ops)
        queues = {engine: [] for engine in SLOT_LIMITS}
        for i, op in enumerate(ops):
            if indegree[i] == 0:
                heapq.heappush(queues[op["engine"]], (-score(i), i))

        bundles = []
        scheduled = 0
        scheduled_cycle = [-1] * len(ops)
        cycle = 0

        def soft_ready(op_id, selected_set):
            for dep in ops[op_id].get("soft_deps", ()):
                if dep in selected_set:
                    continue
                if scheduled_cycle[dep] != -1 and scheduled_cycle[dep] < cycle:
                    continue
                return False
            return True

        while scheduled < len(ops):
            bundle = {}
            chosen = []
            selected_set = set()
            while True:
                progress = False
                for engine in ("alu", "valu", "load", "store", "flow"):
                    q = queues[engine]
                    skipped = []
                    slots = bundle.setdefault(engine, [])
                    while q and len(slots) < SLOT_LIMITS[engine]:
                        prio, op_id = heapq.heappop(q)
                        if op_id in selected_set:
                            continue
                        if ready_cycle[op_id] <= cycle and soft_ready(op_id, selected_set):
                            slots.append(ops[op_id]["slot"])
                            chosen.append(op_id)
                            selected_set.add(op_id)
                            progress = True
                        else:
                            skipped.append((prio, op_id))
                    for item in skipped:
                        heapq.heappush(q, item)
                if not progress:
                    break

            bundle = {engine: slots for engine, slots in bundle.items() if slots}

            if not bundle:
                raise RuntimeError("Scheduler created an empty cycle")

            bundles.append(bundle)
            for op_id in chosen:
                scheduled += 1
                scheduled_cycle[op_id] = cycle
                for succ in succs[op_id]:
                    indegree[succ] -= 1
                    ready_cycle[succ] = max(ready_cycle[succ], cycle + 1)
                    if indegree[succ] == 0:
                        engine = ops[succ]["engine"]
                        heapq.heappush(queues[engine], (-score(succ), succ))
            cycle += 1
        return bundles

    def build_scalar_kernel(
        self, forest_height: int, n_nodes: int, batch_size: int, rounds: int
    ):
        tmp1 = self.alloc_scratch("tmp1")
        tmp2 = self.alloc_scratch("tmp2")
        tmp3 = self.alloc_scratch("tmp3")
        init_vars = [
            "rounds",
            "n_nodes",
            "batch_size",
            "forest_height",
            "forest_values_p",
            "inp_indices_p",
            "inp_values_p",
        ]
        for v in init_vars:
            self.alloc_scratch(v, 1)
        for i, v in enumerate(init_vars):
            self.add("load", ("const", tmp1, i))
            self.add("load", ("load", self.scratch[v], tmp1))

        zero_const = self.scratch_const(0)
        one_const = self.scratch_const(1)
        two_const = self.scratch_const(2)

        self.add("flow", ("pause",))
        self.add("debug", ("comment", "Starting loop"))

        body = []
        tmp_idx = self.alloc_scratch("tmp_idx")
        tmp_val = self.alloc_scratch("tmp_val")
        tmp_node_val = self.alloc_scratch("tmp_node_val")
        tmp_addr = self.alloc_scratch("tmp_addr")

        for round in range(rounds):
            for i in range(batch_size):
                i_const = self.scratch_const(i)
                body.append(("alu", ("+", tmp_addr, self.scratch["inp_indices_p"], i_const)))
                body.append(("load", ("load", tmp_idx, tmp_addr)))
                body.append(("debug", ("compare", tmp_idx, (round, i, "idx"))))
                body.append(("alu", ("+", tmp_addr, self.scratch["inp_values_p"], i_const)))
                body.append(("load", ("load", tmp_val, tmp_addr)))
                body.append(("debug", ("compare", tmp_val, (round, i, "val"))))
                body.append(("alu", ("+", tmp_addr, self.scratch["forest_values_p"], tmp_idx)))
                body.append(("load", ("load", tmp_node_val, tmp_addr)))
                body.append(("debug", ("compare", tmp_node_val, (round, i, "node_val"))))
                body.append(("alu", ("^", tmp_val, tmp_val, tmp_node_val)))
                body.extend(self.build_hash(tmp_val, tmp1, tmp2, round, i))
                body.append(("debug", ("compare", tmp_val, (round, i, "hashed_val"))))
                body.append(("alu", ("%", tmp1, tmp_val, two_const)))
                body.append(("alu", ("==", tmp1, tmp1, zero_const)))
                body.append(("flow", ("select", tmp3, tmp1, one_const, two_const)))
                body.append(("alu", ("*", tmp_idx, tmp_idx, two_const)))
                body.append(("alu", ("+", tmp_idx, tmp_idx, tmp3)))
                body.append(("debug", ("compare", tmp_idx, (round, i, "next_idx"))))
                body.append(("alu", ("<", tmp1, tmp_idx, self.scratch["n_nodes"])))
                body.append(("flow", ("select", tmp_idx, tmp1, tmp_idx, zero_const)))
                body.append(("debug", ("compare", tmp_idx, (round, i, "wrapped_idx"))))
                body.append(("alu", ("+", tmp_addr, self.scratch["inp_indices_p"], i_const)))
                body.append(("store", ("store", tmp_addr, tmp_idx)))
                body.append(("alu", ("+", tmp_addr, self.scratch["inp_values_p"], i_const)))
                body.append(("store", ("store", tmp_addr, tmp_val)))

        self.instrs.extend(self.build(body))
        self.instrs.append({"flow": [("pause",)]})

    def build_vector_kernel(
        self, forest_height: int, n_nodes: int, batch_size: int, rounds: int
    ):
        assert batch_size % VLEN == 0
        n_groups = batch_size // VLEN

        tmp_scalar = self.alloc_scratch("tmp_scalar")
        forest_values_p = self.alloc_scratch("forest_values_p")
        inp_values_p = self.alloc_scratch("inp_values_p")

        const_loads = []
        vector_const_map = {}

        def alloc_const(val, name):
            if val not in vector_const_map:
                addr = self.alloc_scratch(name)
                vector_const_map[val] = addr
                const_loads.append(("const", addr, val))
            return vector_const_map[val]

        one_s = alloc_const(1, "one_s")
        two_s = alloc_const(2, "two_s")
        four_s = alloc_const(4, "four_s")
        zero_s = alloc_const(0, "zero_s")
        shift3_s = alloc_const(3, "shift3_s")
        shift9_s = alloc_const(9, "shift9_s")
        shift16_s = alloc_const(16, "shift16_s")
        shift19_s = alloc_const(19, "shift19_s")
        child_addr_bias_s = alloc_const((1 - 7) % (2**32), "child_addr_bias_s")
        mul9_s = alloc_const(9, "mul9_s")
        mul33_s = alloc_const(33, "mul33_s")
        mul4097_s = alloc_const(4097, "mul4097_s")
        c1_s = alloc_const(0x7ED55D16, "c1_s")
        c2_s = alloc_const(0xC761C23C, "c2_s")
        c3_s = alloc_const(0x165667B1, "c3_s")
        c4_s = alloc_const(0xD3A2646C, "c4_s")
        c5_s = alloc_const(0xFD7046C5, "c5_s")
        c6_s = alloc_const(0xB55A4F09, "c6_s")
        neg_two_s = alloc_const(0xFFFFFFFE, "neg_two_s")
        pushed_child_bias_s = alloc_const((1 - 6 + 1 - 1) % (2**32), "pushed_child_bias_s")  # -5 mod 2^32
        depth3_cache_offsets = [
            alloc_const(offset, f"depth3_cache_off_{offset}") for offset in range(1, 8)
        ]
        const_loads.append(("const", forest_values_p, 7))
        const_loads.append(("const", inp_values_p, 7 + n_nodes + batch_size))

        two_v = self.alloc_vec("two_v")
        zero_v = self.alloc_vec("zero_v")
        shift9_v = self.alloc_vec("shift9_v")
        shift16_v = self.alloc_vec("shift16_v")
        child_addr_bias_v = self.alloc_vec("child_addr_bias_v")
        mul9_v = self.alloc_vec("mul9_v")
        mul33_v = self.alloc_vec("mul33_v")
        mul4097_v = self.alloc_vec("mul4097_v")
        c1_v = self.alloc_vec("c1_v")
        c2_v = self.alloc_vec("c2_v")
        c3_v = self.alloc_vec("c3_v")
        c4_v = self.alloc_vec("c4_v")
        c5_v = self.alloc_vec("c5_v")
        c6_v = self.alloc_vec("c6_v")
        root_v = self.alloc_vec("root_v")
        node1_v = self.alloc_vec("node1_v")
        node2_v = self.alloc_vec("node2_v")
        node3_v = self.alloc_vec("node3_v")
        node4_v = self.alloc_vec("node4_v")
        node5_v = self.alloc_vec("node5_v")
        node6_v = self.alloc_vec("node6_v")
        depth3_nodes_v = [self.alloc_vec(f"node{7 + i}_v") for i in range(8)]
        depth3_select_nodes_v = depth3_nodes_v[2:] + depth3_nodes_v[:2]
        shared_tmp = self.alloc_vec("shared_tmp")
        carry_base_tmp = self.alloc_vec("carry_base_tmp")
        depth3_cache_addr = self.alloc_scratch("depth3_cache_addr")
        depth3_cache_val = self.alloc_scratch("depth3_cache_val")
        depth3_pool_size = 5

        root_s = self.alloc_scratch("root_s")
        node1_s = self.alloc_scratch("node1_s")
        node2_s = self.alloc_scratch("node2_s")
        node3_s = self.alloc_scratch("node3_s")
        node4_s = self.alloc_scratch("node4_s")
        node5_s = self.alloc_scratch("node5_s")
        node6_s = self.alloc_scratch("node6_s")
        node2_addr = self.alloc_scratch("node2_addr")
        node4_addr = self.alloc_scratch("node4_addr")
        node5_addr = self.alloc_scratch("node5_addr")
        node6_addr = self.alloc_scratch("node6_addr")

        base_scalar = [
            forest_values_p,
            self.alloc_scratch("base_s_1"),
            self.alloc_scratch("base_s_2"),
            self.alloc_scratch("base_s_3"),
            self.alloc_scratch("base_s_5"),
        ]
        base_scalar_3p = self.alloc_scratch("base_s_3p")
        base_scalar_5p = self.alloc_scratch("base_s_5p")
        base_vec = [
            None,
            None,
            None,
            self.alloc_vec("base_v_3"),
            None,
            self.alloc_vec("base_v_5"),
        ]

        neg_two_v = self.alloc_vec("neg_two_v")
        pushed_child_bias_v = self.alloc_vec("pushed_child_bias_v")
        root_t_v = self.alloc_vec("root_t_v")
        base_v_3p = self.alloc_vec("base_v_3p")
        base_v_5p = self.alloc_vec("base_v_5p")

        group_addrs = []
        for group in range(n_groups):
            group_addrs.append(self.alloc_scratch(f"group_addr_{group}"))
        depth3_tmpa = [self.alloc_vec(f"depth3_tmpa_{i}") for i in range(depth3_pool_size)]
        depth3_tmpb = [self.alloc_vec(f"depth3_tmpb_{i}") for i in range(depth3_pool_size)]

        block_size = VLEN
        inner_offset_consts = [zero_s]
        for inner in range(1, block_size):
            inner_offset_consts.append(alloc_const(inner * VLEN, f"inner_offset_{inner}"))
        block_offset_consts = {}
        for block_start in range(0, n_groups, block_size):
            block_offset_consts[block_start] = alloc_const(
                block_start * VLEN, f"block_offset_{block_start}"
            )

        groups = []
        for group in range(n_groups):
            groups.append(
                {
                    "val": self.alloc_vec(f"val_{group}"),
                    "path": self.alloc_vec(f"path_{group}"),
                    "tmp1": self.alloc_vec(f"tmp1_{group}"),
                    "tmp2": self.alloc_vec(f"tmp2_{group}"),
                }
            )

        base_offset_3 = alloc_const(7, "base_offset_3")
        base_offset_5 = alloc_const(11, "base_offset_5")
        all_ops = []

        def add_op(engine, slot, deps=(), soft_deps=()):
            all_ops.append(
                {
                    "engine": engine,
                    "slot": slot,
                    "deps": list(deps),
                    "soft_deps": list(soft_deps),
                }
            )
            return len(all_ops) - 1

        const_ready = {}
        for slot in const_loads:
            const_ready[slot[1]] = add_op("load", slot)

        base_ready = [const_ready[forest_values_p]]
        base_ready.append(
            add_op(
                "alu",
                ("+", base_scalar[1], forest_values_p, one_s),
                (const_ready[forest_values_p], const_ready[one_s]),
            )
        )
        base_ready.append(
            add_op(
                "alu",
                ("+", base_scalar[2], forest_values_p, shift3_s),
                (const_ready[forest_values_p], const_ready[shift3_s]),
            )
        )
        base_ready.append(
            add_op(
                "alu",
                ("+", base_scalar[3], forest_values_p, base_offset_3),
                (const_ready[forest_values_p], const_ready[base_offset_3]),
            )
        )
        base_ready.append(
            add_op(
                "alu",
                ("+", base_scalar[4], forest_values_p, base_offset_5),
                (const_ready[forest_values_p], const_ready[base_offset_5]),
            )
        )

        root_ready = add_op(
            "load",
            ("load", root_s, forest_values_p),
            (const_ready[forest_values_p],),
        )
        node1_ready = add_op("load", ("load", node1_s, base_scalar[1]), (base_ready[1],))
        node2_addr_ready = add_op(
            "alu",
            ("+", node2_addr, base_scalar[1], one_s),
            (base_ready[1], const_ready[one_s]),
        )
        node2_ready = add_op("load", ("load", node2_s, node2_addr), (node2_addr_ready,))
        node3_ready = add_op("load", ("load", node3_s, base_scalar[2]), (base_ready[2],))
        node4_addr_ready = add_op(
            "alu",
            ("+", node4_addr, base_scalar[2], one_s),
            (base_ready[2], const_ready[one_s]),
        )
        node4_ready = add_op("load", ("load", node4_s, node4_addr), (node4_addr_ready,))
        node5_addr_ready = add_op(
            "alu",
            ("+", node5_addr, base_scalar[2], two_s),
            (base_ready[2], const_ready[two_s]),
        )
        node5_ready = add_op("load", ("load", node5_s, node5_addr), (node5_addr_ready,))
        node6_addr_ready = add_op(
            "alu",
            ("+", node6_addr, base_scalar[2], shift3_s),
            (base_ready[2], const_ready[shift3_s]),
        )
        node6_ready = add_op("load", ("load", node6_s, node6_addr), (node6_addr_ready,))

        broadcast_ready = {}
        constant_broadcasts = [
            ("vbroadcast", two_v, two_s),
            ("vbroadcast", zero_v, zero_s),
            ("vbroadcast", shift9_v, shift9_s),
            ("vbroadcast", shift16_v, shift16_s),
            ("vbroadcast", child_addr_bias_v, child_addr_bias_s),
            ("vbroadcast", mul9_v, mul9_s),
            ("vbroadcast", mul33_v, mul33_s),
            ("vbroadcast", mul4097_v, mul4097_s),
            ("vbroadcast", c1_v, c1_s),
            ("vbroadcast", c2_v, c2_s),
            ("vbroadcast", c3_v, c3_s),
            ("vbroadcast", c4_v, c4_s),
            ("vbroadcast", c5_v, c5_s),
            ("vbroadcast", c6_v, c6_s),
            ("vbroadcast", neg_two_v, neg_two_s),
            ("vbroadcast", pushed_child_bias_v, pushed_child_bias_s),
        ]
        for slot in constant_broadcasts:
            broadcast_ready[slot[1]] = add_op("valu", slot, (const_ready[slot[2]],))

        broadcast_ready[root_v] = add_op("valu", ("vbroadcast", root_v, root_s), (root_ready,))
        broadcast_ready[node1_v] = add_op("valu", ("vbroadcast", node1_v, node1_s), (node1_ready,))
        broadcast_ready[node2_v] = add_op("valu", ("vbroadcast", node2_v, node2_s), (node2_ready,))
        broadcast_ready[node3_v] = add_op("valu", ("vbroadcast", node3_v, node3_s), (node3_ready,))
        broadcast_ready[node4_v] = add_op("valu", ("vbroadcast", node4_v, node4_s), (node4_ready,))
        broadcast_ready[node5_v] = add_op("valu", ("vbroadcast", node5_v, node5_s), (node5_ready,))
        broadcast_ready[node6_v] = add_op("valu", ("vbroadcast", node6_v, node6_s), (node6_ready,))
        depth3_broadcast_ready = []
        prev_depth3_addr = None
        prev_depth3_val = None
        for offset, node_v in enumerate(depth3_nodes_v):
            if offset == 0:
                load_deps = [base_ready[3]]
                if prev_depth3_val is not None:
                    load_deps.append(prev_depth3_val)
                node_ready = add_op(
                    "load",
                    ("load", depth3_cache_val, base_scalar[3]),
                    tuple(load_deps),
                )
            else:
                offset_addr = depth3_cache_offsets[offset - 1]
                addr_deps = [base_ready[3], const_ready[offset_addr]]
                if prev_depth3_addr is not None:
                    addr_deps.append(prev_depth3_addr)
                addr_ready = add_op(
                    "alu",
                    ("+", depth3_cache_addr, base_scalar[3], offset_addr),
                    tuple(addr_deps),
                )
                load_deps = [addr_ready]
                if prev_depth3_val is not None:
                    load_deps.append(prev_depth3_val)
                node_ready = add_op(
                    "load",
                    ("load", depth3_cache_val, depth3_cache_addr),
                    tuple(load_deps),
                )
                prev_depth3_addr = node_ready
            bcast = add_op("valu", ("vbroadcast", node_v, depth3_cache_val), (node_ready,))
            depth3_broadcast_ready.append(bcast)
            prev_depth3_val = bcast
        broadcast_ready[base_vec[3]] = add_op(
            "valu",
            ("vbroadcast", base_vec[3], base_scalar[3]),
            (base_ready[3],),
        )
        broadcast_ready[base_vec[5]] = add_op(
            "valu",
            ("vbroadcast", base_vec[5], base_scalar[4]),
            (base_ready[4],),
        )

        # --- c6-push init: pushed base addresses ---
        # base_scalar_3p = base_scalar[3] + 3 = forest_values_p + 10
        base_ready_3p = add_op(
            "alu",
            ("+", base_scalar_3p, base_scalar[3], shift3_s),
            (base_ready[3], const_ready[shift3_s]),
        )
        # base_scalar_5p = base_scalar[4] + 3 = forest_values_p + 14
        base_ready_5p = add_op(
            "alu",
            ("+", base_scalar_5p, base_scalar[4], shift3_s),
            (base_ready[4], const_ready[shift3_s]),
        )
        broadcast_ready[base_v_3p] = add_op(
            "valu",
            ("vbroadcast", base_v_3p, base_scalar_3p),
            (base_ready_3p,),
        )
        broadcast_ready[base_v_5p] = add_op(
            "valu",
            ("vbroadcast", base_v_5p, base_scalar_5p),
            (base_ready_5p,),
        )

        # --- c6-push init: transform node vectors in-place (XOR with c6_v) ---
        # node1_v..node6_v
        broadcast_ready[node1_v] = add_op(
            "valu", ("^", node1_v, node1_v, c6_v),
            (broadcast_ready[node1_v], broadcast_ready[c6_v]),
        )
        broadcast_ready[node2_v] = add_op(
            "valu", ("^", node2_v, node2_v, c6_v),
            (broadcast_ready[node2_v], broadcast_ready[c6_v]),
        )
        broadcast_ready[node3_v] = add_op(
            "valu", ("^", node3_v, node3_v, c6_v),
            (broadcast_ready[node3_v], broadcast_ready[c6_v]),
        )
        broadcast_ready[node4_v] = add_op(
            "valu", ("^", node4_v, node4_v, c6_v),
            (broadcast_ready[node4_v], broadcast_ready[c6_v]),
        )
        broadcast_ready[node5_v] = add_op(
            "valu", ("^", node5_v, node5_v, c6_v),
            (broadcast_ready[node5_v], broadcast_ready[c6_v]),
        )
        broadcast_ready[node6_v] = add_op(
            "valu", ("^", node6_v, node6_v, c6_v),
            (broadcast_ready[node6_v], broadcast_ready[c6_v]),
        )
        # depth3_nodes_v[0..7] - transform in place
        depth3_xform_ops = []
        for di in range(8):
            depth3_broadcast_ready[di] = add_op(
                "valu", ("^", depth3_nodes_v[di], depth3_nodes_v[di], c6_v),
                (depth3_broadcast_ready[di], broadcast_ready[c6_v]),
            )
            depth3_xform_ops.append(depth3_broadcast_ready[di])
        # last_depth3_broadcast: all transforms must complete
        # Use the original last broadcast + all transform ops as barrier
        last_depth3_broadcast = depth3_broadcast_ready[-1]

        # --- c6-push init: root_t_v = root_v ^ c6_v ---
        broadcast_ready[root_t_v] = add_op(
            "valu", ("^", root_t_v, root_v, c6_v),
            (broadcast_ready[root_v], broadcast_ready[c6_v]),
        )

        # No depth-4 memory transform needed; handled at use-time

        group_addr_ready = {}
        for block_start in range(0, n_groups, block_size):
            group_addr_ready[block_start] = add_op(
                "alu",
                ("+", group_addrs[block_start], inp_values_p, block_offset_consts[block_start]),
                (const_ready[inp_values_p], const_ready[block_offset_consts[block_start]]),
            )
        for block_start in range(0, n_groups, block_size):
            block_addr = group_addrs[block_start]
            block_ready = group_addr_ready[block_start]
            for inner in range(1, min(block_size, n_groups - block_start)):
                group_addr_ready[block_start + inner] = add_op(
                    "alu",
                    (
                        "+",
                        group_addrs[block_start + inner],
                        block_addr,
                        inner_offset_consts[inner],
                    ),
                    (block_ready, const_ready[inner_offset_consts[inner]]),
                )

        vload_ready = {}
        for group, regs in enumerate(groups):
            vload_ready[group] = add_op(
                "load",
                ("vload", regs["val"], group_addrs[group]),
                (group_addr_ready[group],),
            )

        # Hash-related broadcasts needed by round 0 xor0
        hash_broadcast_keys = [
            two_v, zero_v, shift9_v, shift16_v, child_addr_bias_v,
            mul9_v, mul33_v, mul4097_v, c1_v, c2_v, c3_v, c4_v, c5_v, c6_v,
            root_v, root_t_v, neg_two_v, pushed_child_bias_v,
        ]
        essential_init_deps = list(set(
            list(const_ready.values()) +
            [broadcast_ready[k] for k in hash_broadcast_keys]
        ))
        # Deferred broadcasts: node1-6_v for depth 1-2, base_vec[3] for depth 2-3
        depth1_init_deps = [broadcast_ready[node1_v], broadcast_ready[node2_v]]
        depth2_init_deps = [
            broadcast_ready[node3_v], broadcast_ready[node4_v],
            broadcast_ready[node5_v], broadcast_ready[node6_v],
            broadcast_ready[base_vec[3]],
            broadcast_ready[base_vec[5]],
            broadcast_ready[base_v_3p],
            broadcast_ready[base_v_5p],
        ]
        # last_depth3_broadcast already updated after transform

        last_val = [None] * n_groups
        last_path = [None] * n_groups
        shared_dep = None
        depth3_pool_dep = [None] * depth3_pool_size

        def expand_deps(dep):
            if dep is None:
                return []
            if isinstance(dep, dict):
                deps = []
                for key in ("p0", "p1"):
                    if key in dep and dep[key] is not None:
                        val = dep[key]
                        if isinstance(val, list):
                            deps.extend(val)
                        else:
                            deps.append(val)
                return deps
            if isinstance(dep, list):
                return dep.copy()
            return [dep]

        prev_pushed = False
        for round_i in range(rounds):
            depth = round_i % (forest_height + 1)
            wrap_round = depth == forest_height
            is_final_round = round_i == rounds - 1
            is_pushed = (depth <= 3 or wrap_round) and not is_final_round
            uses_transformed_source = prev_pushed
            for group, regs in enumerate(groups):
                xor_src = regs["tmp1"]
                xor0_deps = []
                next_path_base = None
                if depth == 0:
                    # Change 3: depth-0 XOR source
                    if uses_transformed_source:
                        xor_src = root_t_v
                    else:
                        xor_src = root_v
                elif depth == 1:
                    mask_deps = list(expand_deps(last_path[group]))
                    if round_i == 1 and group == 0:
                        mask_deps.extend(depth1_init_deps)
                    # Change 4: depth-1 selector swap when prev_pushed
                    if uses_transformed_source:
                        # Swap: parity from depth 0 is inverted
                        node = add_op(
                            "flow",
                            ("vselect", regs["tmp1"], regs["path"], node1_v, node2_v),
                            tuple(mask_deps),
                        )
                    else:
                        node = add_op(
                            "flow",
                            ("vselect", regs["tmp1"], regs["path"], node2_v, node1_v),
                            tuple(mask_deps),
                        )
                    xor0_deps.append(node)
                elif depth == 2:
                    carry = last_path[group]
                    if not isinstance(carry, dict) or carry.get("kind") != "carry2":
                        raise RuntimeError("depth2 expects carry2 path state")
                    else:
                        p0_ready = expand_deps(carry["p0"])
                        p1_deps = expand_deps(carry["p1"])
                        if round_i == 2 and group == 0:
                            p0_ready.extend(depth2_init_deps)
                            p1_deps.extend(depth2_init_deps)
                        copy_deps = list(p1_deps)
                        base_deps = list(p0_ready)
                        if shared_dep is not None:
                            copy_deps.append(shared_dep)
                            base_deps.append(shared_dep)
                        p1_copy = add_op(
                            "valu",
                            ("+", shared_tmp, regs["tmp2"], zero_v),
                            tuple(copy_deps),
                        )
                        # Change 5: depth-2 selector and arithmetic changes
                        if uses_transformed_source and is_pushed:
                            # Swap vselect arguments
                            left_sel = add_op(
                                "flow",
                                ("vselect", regs["tmp1"], shared_tmp, node3_v, node4_v),
                                (p1_copy,),
                            )
                            right_sel = add_op(
                                "flow",
                                ("vselect", regs["tmp2"], shared_tmp, node5_v, node6_v),
                                (p1_copy, left_sel),
                            )
                            base_p0 = add_op(
                                "flow",
                                ("vselect", carry_base_tmp, regs["path"], base_v_3p, base_v_5p),
                                tuple(base_deps),
                            )
                            node = add_op(
                                "flow",
                                ("vselect", regs["tmp1"], regs["path"], regs["tmp1"], regs["tmp2"]),
                                tuple(p0_ready + [left_sel, right_sel]),
                            )
                            xor0_deps.append(node)
                            if not is_final_round:
                                # Use neg_two_v and pushed bases
                                next_path_base = add_op(
                                    "valu",
                                    ("multiply_add", regs["path"], shared_tmp, neg_two_v, carry_base_tmp),
                                    (node, base_p0),
                                )
                                shared_dep = next_path_base
                            else:
                                shared_dep = node
                        else:
                            left_sel = add_op(
                                "flow",
                                ("vselect", regs["tmp1"], shared_tmp, node4_v, node3_v),
                                (p1_copy,),
                            )
                            right_sel = add_op(
                                "flow",
                                ("vselect", regs["tmp2"], shared_tmp, node6_v, node5_v),
                                (p1_copy, left_sel),
                            )
                            base_p0 = add_op(
                                "flow",
                                ("vselect", carry_base_tmp, regs["path"], base_vec[5], base_vec[3]),
                                tuple(base_deps),
                            )
                            node = add_op(
                                "flow",
                                ("vselect", regs["tmp1"], regs["path"], regs["tmp2"], regs["tmp1"]),
                                tuple(p0_ready + [left_sel, right_sel]),
                            )
                            xor0_deps.append(node)
                            if not is_final_round:
                                next_path_base = add_op(
                                    "valu",
                                    ("multiply_add", regs["path"], shared_tmp, two_v, carry_base_tmp),
                                    (node, base_p0),
                                )
                                shared_dep = next_path_base
                            else:
                                shared_dep = node
                elif depth == 3:
                    deps = expand_deps(last_path[group])
                    deps.extend(depth3_xform_ops)
                    pool_slot = group % depth3_pool_size
                    pool_dep = depth3_pool_dep[pool_slot]
                    if pool_dep is not None:
                        deps.append(pool_dep)
                    tmpa = depth3_tmpa[pool_slot]
                    tmpb = depth3_tmpb[pool_slot]
                    def lane_deps(lane):
                        if isinstance(last_path[group], list):
                            lane_dep_list = [last_path[group][lane]]
                            lane_dep_list.extend(depth3_xform_ops)
                            if pool_dep is not None:
                                lane_dep_list.append(pool_dep)
                            return tuple(lane_dep_list)
                        return tuple(deps)
                    bit0_left = [
                        add_op(
                            "alu",
                            ("&", tmpb + lane, regs["path"] + lane, one_s),
                            lane_deps(lane),
                        )
                        for lane in range(VLEN)
                    ]
                    pair01 = add_op(
                        "flow",
                        ("vselect", regs["tmp1"], tmpb, depth3_select_nodes_v[1], depth3_select_nodes_v[0]),
                        tuple(bit0_left),
                    )
                    pair23 = add_op(
                        "flow",
                        ("vselect", regs["tmp2"], tmpb, depth3_select_nodes_v[3], depth3_select_nodes_v[2]),
                        tuple(bit0_left),
                    )
                    bit1_left = [
                        add_op(
                            "alu",
                            ("&", tmpa + lane, regs["path"] + lane, two_s),
                            lane_deps(lane),
                        )
                        for lane in range(VLEN)
                    ]
                    left_half = add_op(
                        "flow",
                        ("vselect", regs["tmp1"], tmpa, regs["tmp2"], regs["tmp1"]),
                        (pair01, pair23, *bit1_left),
                    )
                    pair45 = add_op(
                        "flow",
                        ("vselect", regs["tmp2"], tmpb, depth3_select_nodes_v[5], depth3_select_nodes_v[4]),
                        (*bit0_left, left_half),
                    )
                    pair67 = add_op(
                        "flow",
                        ("vselect", tmpb, tmpb, depth3_select_nodes_v[7], depth3_select_nodes_v[6]),
                        (*bit0_left, left_half, pair45),
                    )
                    right_half = add_op(
                        "flow",
                        ("vselect", regs["tmp2"], tmpa, tmpb, regs["tmp2"]),
                        (pair45, pair67),
                    )
                    bit2 = [
                        add_op(
                            "alu",
                            ("&", tmpb + lane, regs["path"] + lane, four_s),
                            (right_half,),
                        )
                        for lane in range(VLEN)
                    ]
                    node = add_op(
                        "flow",
                        ("vselect", regs["tmp1"], tmpb, regs["tmp2"], regs["tmp1"]),
                        (left_half, right_half, *bit2),
                    )
                    depth3_pool_dep[pool_slot] = node
                    xor0_deps.append(node)
                    if not is_final_round:
                        # Change 6: depth-3 path arithmetic changes
                        if is_pushed:
                            next_path_base = add_op(
                                "valu",
                                ("multiply_add", regs["path"], regs["path"], two_v, pushed_child_bias_v),
                                tuple(bit2),
                            )
                        else:
                            next_path_base = add_op(
                                "valu",
                                ("multiply_add", regs["path"], regs["path"], two_v, child_addr_bias_v),
                                tuple(bit2),
                            )
                else:
                    deps = expand_deps(last_path[group])
                    node_loads = [
                        add_op(
                            "load",
                            ("load_offset", regs["tmp1"], regs["path"], lane),
                            (deps[lane],) if isinstance(last_path[group], list) else tuple(deps),
                        )
                        for lane in range(VLEN)
                    ]
                    if uses_transformed_source:
                        # XOR loaded nodes with c6 to compensate for pushed prev round
                        c6_xor_node = add_op(
                            "valu",
                            ("^", regs["tmp1"], regs["tmp1"], c6_v),
                            tuple(node_loads),
                        )
                        xor0_deps.append(c6_xor_node)
                    else:
                        xor0_deps.extend(node_loads)
                    if not wrap_round and not is_final_round:
                        next_path_base = add_op(
                            "valu",
                            (
                                "multiply_add",
                                regs["path"],
                                regs["path"],
                                two_v,
                                child_addr_bias_v,
                            ),
                            tuple(node_loads),
                        )

                if last_val[group] is not None:
                    xor0_deps.append(last_val[group])
                if round_i == 0:
                    xor0_deps.extend(essential_init_deps)
                    xor0_deps.append(vload_ready[group])
                xor0 = add_op("valu", ("^", regs["val"], regs["val"], xor_src), tuple(xor0_deps))
                stage1 = add_op(
                    "valu",
                    ("multiply_add", regs["val"], regs["val"], mul4097_v, c1_v),
                    (xor0,),
                )
                shift19_ops = [
                    add_op(
                        "alu",
                        (">>", regs["tmp2"] + lane, regs["val"] + lane, shift19_s),
                        (stage1,),
                    )
                        for lane in range(VLEN)
                ]
                xor_c2 = add_op("valu", ("^", regs["tmp1"], regs["val"], c2_v), (stage1,))
                stage2 = add_op(
                    "valu",
                    ("^", regs["val"], regs["tmp2"], regs["tmp1"]),
                    (*shift19_ops, xor_c2),
                )
                stage3 = add_op(
                    "valu",
                    ("multiply_add", regs["val"], regs["val"], mul33_v, c3_v),
                    (stage2,),
                )
                shift9 = add_op("valu", ("<<", regs["tmp2"], regs["val"], shift9_v), (stage3,))
                add_c4 = add_op("valu", ("+", regs["tmp1"], regs["val"], c4_v), (stage3,))
                stage4 = add_op(
                    "valu",
                    ("^", regs["val"], regs["tmp2"], regs["tmp1"]),
                    (shift9, add_c4),
                )
                stage5 = add_op(
                    "valu",
                    ("multiply_add", regs["val"], regs["val"], mul9_v, c5_v),
                    (stage4,),
                )
                shift16 = add_op("valu", (">>", regs["tmp2"], regs["val"], shift16_v), (stage5,))

                # Change 7: hash tail - skip xor_c6 when is_pushed
                if is_pushed:
                    # Compute w = val ^ (val >> 16), skip c6
                    stage6 = add_op(
                        "valu",
                        ("^", regs["val"], regs["val"], regs["tmp2"]),
                        (shift16,),
                    )
                    last_val[group] = stage6
                    if wrap_round:
                        last_path[group] = None
                    elif depth == 0:
                        # Parity is inverted (w & 1 = stage6_real & 1 ^ 1)
                        parity_ops = [
                            add_op(
                                "alu",
                                ("&", regs["path"] + lane, regs["val"] + lane, one_s),
                                (stage6,),
                            )
                            for lane in range(VLEN)
                        ]
                        last_path[group] = parity_ops
                    elif depth == 1:
                        p0_state = last_path[group]
                        parity_ops = [
                            add_op(
                                "alu",
                                ("&", regs["tmp2"] + lane, regs["val"] + lane, one_s),
                                (stage6,),
                            )
                            for lane in range(VLEN)
                        ]
                        last_path[group] = {
                            "kind": "carry2",
                            "p0": p0_state if isinstance(p0_state, list) else expand_deps(p0_state),
                            "p1": parity_ops,
                        }
                    else:
                        # depth 2 or 3
                        parity_ops = [
                            add_op(
                                "alu",
                                ("&", regs["tmp2"] + lane, regs["val"] + lane, one_s),
                                (stage6,),
                            )
                            for lane in range(VLEN)
                        ]
                        # Change 5/6: use "-" instead of "+" for path_add
                        last_path[group] = [
                            add_op(
                                "alu",
                                (
                                    "-",
                                    regs["path"] + lane,
                                    regs["path"] + lane,
                                    regs["tmp2"] + lane,
                                ),
                                (parity_ops[lane], next_path_base),
                            )
                            for lane in range(VLEN)
                        ]
                else:
                    # Not pushed: full stage6 with c6
                    xor_c6 = add_op("valu", ("^", regs["tmp1"], regs["val"], c6_v), (stage5,))
                    final_deps = [shift16, xor_c6]
                    if is_final_round:
                        stage6 = add_op(
                            "valu",
                            ("^", regs["val"], regs["tmp2"], regs["tmp1"]),
                            final_deps,
                        )
                        last_val[group] = stage6
                    elif wrap_round:
                        stage6 = add_op(
                            "valu",
                            ("^", regs["val"], regs["tmp2"], regs["tmp1"]),
                            final_deps,
                        )
                        last_val[group] = stage6
                        last_path[group] = None
                    else:
                        stage6 = add_op(
                            "valu",
                            ("^", regs["val"], regs["tmp2"], regs["tmp1"]),
                            final_deps,
                        )
                        last_val[group] = stage6
                        if depth == 0:
                            parity_ops = [
                                add_op(
                                    "alu",
                                    ("&", regs["path"] + lane, regs["val"] + lane, one_s),
                                    (stage6,),
                                )
                                for lane in range(VLEN)
                            ]
                            last_path[group] = parity_ops
                        else:
                            if depth == 1:
                                p0_state = last_path[group]
                                parity_ops = [
                                    add_op(
                                        "alu",
                                        ("&", regs["tmp2"] + lane, regs["val"] + lane, one_s),
                                        (stage6,),
                                    )
                                    for lane in range(VLEN)
                                ]
                                last_path[group] = {
                                    "kind": "carry2",
                                    "p0": p0_state if isinstance(p0_state, list) else expand_deps(p0_state),
                                    "p1": parity_ops,
                                }
                            else:
                                parity_ops = [
                                    add_op(
                                        "alu",
                                        ("&", regs["tmp2"] + lane, regs["val"] + lane, one_s),
                                        (stage6,),
                                    )
                                    for lane in range(VLEN)
                                ]
                                last_path[group] = [
                                    add_op(
                                        "alu",
                                        (
                                            "+",
                                            regs["path"] + lane,
                                            regs["path"] + lane,
                                            regs["tmp2"] + lane,
                                        ),
                                        (parity_ops[lane], next_path_base),
                                    )
                                    for lane in range(VLEN)
                                ]
            prev_pushed = is_pushed

        for group, regs in enumerate(groups):
            add_op("store", ("vstore", group_addrs[group], regs["val"]), (last_val[group],))

        self.instrs.extend(self.schedule_ops(all_ops))

    def build_kernel(
        self, forest_height: int, n_nodes: int, batch_size: int, rounds: int
    ):
        if batch_size % VLEN == 0:
            self.build_vector_kernel(forest_height, n_nodes, batch_size, rounds)
        else:
            self.build_scalar_kernel(forest_height, n_nodes, batch_size, rounds)

BASELINE = 147734

def do_kernel_test(
    forest_height: int,
    rounds: int,
    batch_size: int,
    seed: int = 123,
    trace: bool = False,
    prints: bool = False,
):
    print(f"{forest_height=}, {rounds=}, {batch_size=}")
    random.seed(seed)
    forest = Tree.generate(forest_height)
    inp = Input.generate(forest, batch_size, rounds)
    mem = build_mem_image(forest, inp)

    kb = KernelBuilder()
    kb.build_kernel(forest.height, len(forest.values), len(inp.indices), rounds)
    # print(kb.instrs)

    value_trace = {}
    machine = Machine(
        mem,
        kb.instrs,
        kb.debug_info(),
        n_cores=N_CORES,
        value_trace=value_trace,
        trace=trace,
    )
    machine.prints = prints
    machine.enable_pause = False
    machine.run()
    for ref_mem in reference_kernel2(mem, value_trace):
        pass
    inp_values_p = ref_mem[6]
    if prints:
        print(machine.mem[inp_values_p : inp_values_p + len(inp.values)])
        print(ref_mem[inp_values_p : inp_values_p + len(inp.values)])
    assert (
        machine.mem[inp_values_p : inp_values_p + len(inp.values)]
        == ref_mem[inp_values_p : inp_values_p + len(inp.values)]
    ), "Incorrect final values"

    print("CYCLES: ", machine.cycle)
    print("Speedup over baseline: ", BASELINE / machine.cycle)
    return machine.cycle


class Tests(unittest.TestCase):
    def test_ref_kernels(self):
        """
        Test the reference kernels against each other
        """
        random.seed(123)
        for i in range(10):
            f = Tree.generate(4)
            inp = Input.generate(f, 10, 6)
            mem = build_mem_image(f, inp)
            reference_kernel(f, inp)
            for _ in reference_kernel2(mem, {}):
                pass
            assert inp.indices == mem[mem[5] : mem[5] + len(inp.indices)]
            assert inp.values == mem[mem[6] : mem[6] + len(inp.values)]

    def test_kernel_trace(self):
        # Full-scale example for performance testing
        do_kernel_test(10, 16, 256, trace=True, prints=False)

    # Passing this test is not required for submission, see submission_tests.py for the actual correctness test
    # You can uncomment this if you think it might help you debug
    # def test_kernel_correctness(self):
    #     for batch in range(1, 3):
    #         for forest_height in range(3):
    #             do_kernel_test(
    #                 forest_height + 2, forest_height + 4, batch * 16 * VLEN * N_CORES
    #             )

    def test_kernel_cycles(self):
        do_kernel_test(10, 16, 256)


# To run all the tests:
#    python perf_takehome.py
# To run a specific test:
#    python perf_takehome.py Tests.test_kernel_cycles
# To view a hot-reloading trace of all the instructions:  **Recommended debug loop**
# NOTE: The trace hot-reloading only works in Chrome. In the worst case if things aren't working, drag trace.json onto https://ui.perfetto.dev/
#    python perf_takehome.py Tests.test_kernel_trace
# Then run `python watch_trace.py` in another tab, it'll open a browser tab, then click "Open Perfetto"
# You can then keep that open and re-run the test to see a new trace.

# To run the proper checks to see which thresholds you pass:
#    python tests/submission_tests.py

if __name__ == "__main__":
    unittest.main()
