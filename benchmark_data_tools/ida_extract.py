import json
import os
import pickle
import sys
from collections import defaultdict

import idaapi
import idautils
import idc
import networkx as nx


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from base import BinaryBase


class BinaryData(BinaryBase):
    def __init__(self, unstrip_path):
        super().__init__(unstrip_path)
        self.fix_up()

    def fix_up(self):
        for addr in self.addr2name:
            idc.create_insn(addr)
            idc.add_func(addr)

    def get_asm(self, func_addr):
        instructions = []
        for inst in idautils.FuncItems(func_addr):
            instructions.append(idc.GetDisasm(inst))
        return instructions

    def get_rawbytes(self, func_addr):
        raw_bytes = b""
        for inst in idautils.FuncItems(func_addr):
            raw_bytes += idc.get_bytes(inst, idc.get_item_size(inst))
        return raw_bytes

    def get_cfg(self, func_addr):
        def get_block_attr(block, func_addr_set):
            asm_list, raw = [], b""
            curr_addr = block.start_ea
            if curr_addr not in func_addr_set:
                return -1

            while curr_addr <= block.end_ea:
                asm_list.append(idc.GetDisasm(curr_addr))
                raw += idc.get_bytes(curr_addr, idc.get_item_size(curr_addr))
                curr_addr = idc.next_head(curr_addr, block.end_ea)
            return asm_list, raw

        graph = nx.DiGraph()
        flowchart = idaapi.FlowChart(idaapi.get_func(func_addr), flags=idaapi.FC_PREDS)
        func_addr_set = set(idautils.FuncItems(func_addr))

        for block in flowchart:
            attr = get_block_attr(block, func_addr_set)
            if attr == -1:
                continue

            graph.add_node(block.start_ea, asm=attr[0], raw=attr[1])
            for pred in block.preds():
                if pred.start_ea in func_addr_set:
                    graph.add_edge(pred.start_ea, block.start_ea)
            for succ in block.succs():
                if succ.start_ea in func_addr_set:
                    graph.add_edge(block.start_ea, succ.start_ea)

        return graph

    def extract_all(self):
        for func_addr in idautils.Functions():
            if idc.get_segm_name(func_addr) in [".plt", "extern", ".init", ".fini"]:
                continue

            func_name = self.addr2name[func_addr]
            if func_name == -1:
                func_name = idc.get_func_name(func_addr)

            asm_list = self.get_asm(func_addr)
            raw_bytes = self.get_rawbytes(func_addr)
            cfg = self.get_cfg(func_addr)
            yield (func_name, func_addr, asm_list, raw_bytes, cfg, "")


def load_config_from_argv():
    argv = getattr(idc, "ARGV", [])
    if len(argv) < 2:
        raise RuntimeError("Expected config path in idc.ARGV[1]")

    config_path = argv[1]
    with open(config_path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def main():
    config = load_config_from_argv()
    unstrip_path = config["unstrip_path"]
    output_path = config["output_path"]

    idc.auto_wait()
    binary_data = BinaryData(unstrip_path)

    saved_dict = defaultdict(list)
    with open(output_path, "wb") as fh:
        for func_name, func_addr, asm_list, raw_bytes, cfg, aux in binary_data.extract_all():
            saved_dict[func_name] = [func_addr, asm_list, raw_bytes, cfg, aux]
        pickle.dump(dict(saved_dict), fh, protocol=pickle.HIGHEST_PROTOCOL)

    idc.qexit(0)


if __name__ == "__main__":
    main()
