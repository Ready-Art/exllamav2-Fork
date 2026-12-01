"""Plain greedy decode parity: hybrid GDN with TP graphs vs eager. No MTP/drafter.
Run twice (EXL2_TP_GRAPHS=0 for the eager baseline) and compare ids/text."""
import os
import sys
import torch

sys.path.insert(0, "/home/westfox35/exl2work/exllamav2-Fork")
EXL_DIR = "/home/westfox35/exl2work/models/Qwen3.8-27B-EXL25-6U-HAD-AWQ-HB16"
HF_DIR = "/home/westfox35/exl2work/models/qwen3.8-27B"


def main():
    from transformers import AutoTokenizer
    from exllamav2.tp_mp import TPProcessGroup

    tok = AutoTokenizer.from_pretrained(HF_DIR)
    ids = tok.apply_chat_template(
        [{"role": "user", "content": "Write a short story about a robot learning to paint."}],
        add_generation_prompt=True, enable_thinking=False, return_tensors="pt", return_dict=False)

    pg = TPProcessGroup(EXL_DIR, [19.0, 22.0, 22.0, 22.0], max_seq_len=4096, cache_tokens=4096,
                        cache_base_name="ExLlamaV2Cache_Hybrid", max_batch=1, max_input_len=1024)
    pg.start()
    with torch.inference_mode():
        logits, state = pg.forward_state(ids, last_id_only=True, cpu_logits=True)
        cur = logits.argmax(-1).cpu()
        out = [int(cur.item())]
        for _ in range(40):
            logits, state = pg.forward_state(cur, last_id_only=True, cpu_logits=True)
            cur = logits.argmax(-1).cpu()
            out.append(int(cur.item()))
    pg.close()
    print("GRAPHS_ENABLED=", os.environ.get("EXL2_TP_GRAPHS", "1"))
    print("IDS:", out)
    print("TEXT:", tok.decode(out))


if __name__ == "__main__":
    main()
