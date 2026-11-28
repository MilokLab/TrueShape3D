"""SAM 3 with its image and text encodings kept (stage 2's part evidence, part_split.py): one image encoding per view,
one text encoding per query, queries in bfloat16 (masks agreed with float32 at IoU > 0.95 in 36 of 36 checks, 1.9×
faster). The earlier stage 2 that lived here (a fixed query list judged on the views' visual hull) was replaced by
part_split.py and taken out 10-18 (git history before that commit).
"""
import os

import numpy as np
import torch
from image_to_3d import paths  # noqa: E402  (the models' fp16 copies, 11-02)

THRESHOLD = 0.3


class Sam3Parts:
    """SAM 3 with its image and text encodings kept: one image encoding per view, one text encoding per query."""

    def __init__(self):
        from transformers import Sam3Model, Sam3Processor
        self.proc = Sam3Processor.from_pretrained(paths.model('facebook/sam3'))
        # (11-02) fp32 parameters whatever the stored dtype (its fp16 copy, paths.model): transformers otherwise keeps the
        # stored fp16 and computes in it — one view's query found 17 lights in place of 16
        # (11-28) the copy a model server holds on the CPU (make_asset's, serve.py 'sam3': fp16 as stored) when this step
        # was forked from it — made fp32 on the GPU, the same values
        from image_to_3d import held
        self.model = held('sam3', lambda: paths.built(lambda: Sam3Model.from_pretrained(paths.model('facebook/sam3'), dtype=torch.float32))).to('cuda').float().eval()   # (11-18: 10.5 → 1.3 s, same weights)
        self.text = {}

    @torch.no_grad()
    def view(self, img):
        p = self.proc(images=img, return_tensors='pt').to('cuda')
        return dict(vision=self.model.get_vision_features(pixel_values=p.pixel_values), sizes=p.original_sizes.tolist())

    @torch.no_grad()
    def query(self, view, text, threshold=THRESHOLD):
        """→ (masks [N, H, W] bool, scores [N]) of every instance of `text` in the view."""
        if text not in self.text:
            t = self.proc(text=text, return_tensors='pt').to('cuda')
            self.text[text] = (self.model.get_text_features(input_ids=t.input_ids, attention_mask=t.attention_mask),
                               t.attention_mask)
        emb, am = self.text[text]
        detail = os.environ.get('TIME_DETAIL') == '1'
        if detail:
            import time
            from image_to_3d import acc
            torch.cuda.synchronize()
            t0 = time.time()
        out = self.model(vision_embeds=view['vision'], text_embeds=emb, attention_mask=am)
        if detail:
            torch.cuda.synchronize()
            t1 = time.time()
        r = self.proc.post_process_instance_segmentation(out, threshold=threshold, mask_threshold=0.5,
                                                         target_sizes=view['sizes'])[0]
        res = r['masks'].cpu().numpy().astype(bool), r['scores'].float().cpu().numpy()
        if detail:
            acc('sam3 forward', t1 - t0)
            acc('sam3 post-process (masks to full size, to the CPU)', time.time() - t1)
        return res


    @torch.no_grad()
    def query_many(self, view, texts, threshold=THRESHOLD, batch=None):
        """query() for several words, `batch` (SAM3_BATCH, default 2) per forward: the view's features repeated, each word's
        own cached text features stacked (the same ones query() uses). 10-15: 48 words, batch 2: every score equal, every
        mask but one equal (12 px of 26 000), 1.8× faster, peak 5.05 GB; batch 4 2.5× but 5.8 GB (over 6 on the device).
        (11-18 user: 3 by default where it fits.) A forward none of whose words scores over the threshold (score = sigmoid of the
        query logit × sigmoid of the presence logit, as the post-processing reads it — about nine queries in ten) gives
        no instance: its post-processing (every mask scaled to the picture, to the CPU) is skipped, the result the same.
        self.max_score[word]: each word's best score in the view (any value — the hierarchical search's record)."""
        from transformers.models.sam3.modeling_sam3 import Sam3VisionEncoderOutput
        # (11-18) 3 by default when the card has the room (peak 5.6–6.0 GB on 109 views at 3, 5.05 at 2 — 10-15), else 2
        B = int(batch or os.environ.get('SAM3_BATCH') or (3 if torch.cuda.mem_get_info()[0] >= 6.8e9 else 2))
        self.max_score = {}
        if B <= 1:
            return [self.query(view, w, threshold) for w in texts]
        out_all = []
        for i in range(0, len(texts), B):
            ws = texts[i:i + B]
            for w in ws:
                if w not in self.text:
                    tk = self.proc(text=w, return_tensors='pt').to('cuda')
                    self.text[w] = (self.model.get_text_features(input_ids=tk.input_ids, attention_mask=tk.attention_mask),
                                    tk.attention_mask)
            n = len(ws)
            v = view['vision']
            rep = lambda x: x.expand(n, *x.shape[1:]) if isinstance(x, torch.Tensor) else x
            vb = Sam3VisionEncoderOutput(**{k: (tuple(rep(z) for z in val) if isinstance(val, tuple) else rep(val))
                                            for k, val in v.items()})
            embs = [self.text[w][0] for w in ws]
            # the output object copied and every tensor on it stacked (pooler_output — what Sam3Model reads — is set
            # on it as an attribute, outside the output's own fields)
            import copy
            emb = copy.copy(embs[0])
            for k in set(list(embs[0].keys()) + ['pooler_output']):
                if isinstance(getattr(embs[0], k, None), torch.Tensor):
                    val = torch.cat([getattr(e, k) for e in embs])
                    if k in emb.keys():
                        emb[k] = val
                    object.__setattr__(emb, k, val)
            am = torch.cat([self.text[w][1] for w in ws])
            out = self.model(vision_embeds=vb, text_embeds=emb, attention_mask=am)
            sc = out.pred_logits.float().sigmoid()
            if getattr(out, 'presence_logits', None) is not None:
                sc = sc * out.presence_logits.float().sigmoid()
            best = sc.reshape(n, -1).max(1).values.cpu().numpy()
            self.max_score.update({w: float(b) for w, b in zip(ws, best)})
            if not (best > threshold).any():
                H, W = view['sizes'][0]
                out_all += [(np.zeros((0, H, W), bool), np.zeros(0, np.float32)) for _ in ws]
                continue
            rs = self.proc.post_process_instance_segmentation(out, threshold=threshold, mask_threshold=0.5,
                                                              target_sizes=view['sizes'] * n)
            out_all += [(r['masks'].cpu().numpy().astype(bool), r['scores'].float().cpu().numpy()) for r in rs]
        return out_all
