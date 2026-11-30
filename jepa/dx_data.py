"""Data of the diagnosis predictor Z2 (jepa/train_dx_predictor.py): hist_z contexts, incident-diagnosis targets.

The encoder of a trained hist_z JEPA run stays frozen; only a new predictor Z2 learns. Its samples:
  context    exactly as in JEPA training (jepa_data.context_at), packed as hist_z: [gender + recent] and [history]
  window     days (T + delta, T + delta + L], delta and L drawn as in JEPA (log scale)
  observed   the window holds at least one diagnosis code, i.e. a coded admission or ED visit. Only then do we
             know whether a new diagnosis was given; a window without any code is drawn again (not seen is not
             healthy). In MIMIC, codes exist only for admissions and ED visits, never for outpatient days.
  incident   the codes of the window that are the patient's FIRST mention of that concept, in any diagnosis
             source; codes written again at a later stay (chronic diseases) are left out, and so is [UNK]
  target     the incident codes, as one short sequence for the teacher (real day and time kept, as JEPA targets);
             an observed window without an incident code -> has_dx False ("no new diagnosis", a fixed vector)

Example: codes I10 (hypertension) at stay 1 and stays 2 and 3, N18.3 (CKD 3) first at stay 3.
  window over stay 2 -> observed, no incident code -> "no new diagnosis"
  window over stay 3 -> target = [N18.3]           (I10 is not new)
  window with no stay -> drawn again
"""
import numpy as np
import torch

from jepa_data import CODE, JepaArrays, context_at, log_uniform, pack, pack_contexts


class DxArrays(JepaArrays):
    """JepaArrays plus a lookup of the diagnosis sources."""

    def __init__(self, folder, meta, jcfg, dx_sources):
        super().__init__(folder, meta, jcfg)
        names = ["<pad>"] + meta["sources"]
        missing = [s for s in dx_sources if s not in names]
        if missing:
            raise ValueError(f"diagnosis sources {missing} are not in the arrays' sources")
        self.is_dx = np.array([n in dx_sources for n in names])


def diagnosis_tokens(a, p):
    """Diagnosis codes of patient p, in time order: their token indices and whether each is a first mention.

    First mention = the first time this concept appears among the patient's diagnosis codes. [UNK] is left out:
    it stands for any rare concept, so two [UNK] are not the same disease.
    """
    s, e = a.patient_ptr[p], a.patient_ptr[p + 1]
    idx = np.arange(s, e)
    f = a.f
    idx = idx[(np.asarray(f["ttype"][idx]) == CODE) & a.is_dx[np.asarray(f["source"][idx])]
              & (np.asarray(f["tokens"][idx]) != a.unk_id)]
    first = np.zeros(len(idx), bool)
    if len(idx):
        _, at = np.unique(np.asarray(f["tokens"][idx]), return_index=True)     # first position of each concept
        first[at] = True
    return idx, first


def build_dx_sample(a, p, jcfg, caps, rng, max_pair_tries, use_history=True):
    """One sample for patient p: a context and up to n_pairs observed windows. None if impossible.

    Each target: idx (incident codes, possibly empty), has_dx, delta, length (observed length, as in JEPA)."""
    f = a.f
    age = f["age"]
    e = a.patient_ptr[p + 1]
    last_day = int(age[e - 1])
    dx_idx, first = diagnosis_tokens(a, p)
    if len(dx_idx) == 0:
        return None
    dx_days = np.asarray(age[dx_idx])

    # landmark T: the end of an episode followed by at least one diagnosis code on a later day
    landmarks = a.landmark_idx[a.landmark_ptr[p]:a.landmark_ptr[p + 1]]
    landmarks = landmarks[np.asarray(age[landmarks]) < dx_days.max()]
    if len(landmarks) == 0:
        return None
    t_idx = int(rng.choice(landmarks))
    t_day = int(age[t_idx])
    context = context_at(a, p, t_idx, jcfg, caps, use_history)

    targets = []
    for _ in range(jcfg["n_pairs"]):
        for _ in range(max_pair_tries):
            max_delta = min(jcfg["delta_days"]["max"], last_day - t_day - 1)
            delta = int(log_uniform(rng, jcfg["delta_days"]["min"], max_delta))
            length = max(1, int(log_uniform(rng, jcfg["length_days"]["min"], jcfg["length_days"]["max"])))
            start, end = t_day + delta, t_day + delta + length
            inside = (dx_days > start) & (dx_days <= end)
            if not inside.any():              # no coded visit in the window: not observed, draw again
                continue
            idx = dx_idx[inside & first][:caps["target_cap"]]
            targets.append({"idx": idx, "has_dx": len(idx) > 0, "delta": delta,
                            "length": min(length, last_day - start)})
            break
    if not targets:
        return None
    return {"context": context, "targets": targets}


class DxBatches(torch.utils.data.IterableDataset):
    """Endless batches of Z2 samples from the patients of one split (optionally one fold of them).

    fold: None = every patient; 0 or 1 = only patients whose index p in the split has p % 2 == fold.
    """

    def __init__(self, folder, meta, jcfg, dx_sources, max_pair_tries, model, batch_size, seed, shuffle=True,
                 epochs=None, use_history=True, fold=None):
        super().__init__()
        self.folder, self.meta, self.jcfg, self.dx_sources = str(folder), meta, jcfg, dx_sources
        self.max_pair_tries, self.caps, self.row_len = max_pair_tries, jcfg["models"][model], jcfg["row_len"]
        self.batch_size, self.seed, self.shuffle, self.epochs = batch_size, seed, shuffle, epochs
        self.use_history, self.fold = use_history, fold

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid, nw = (info.id, info.num_workers) if info else (0, 1)
        arrays = DxArrays(self.folder, self.meta, self.jcfg, self.dx_sources)
        patients = np.arange(arrays.n_patients)
        if self.fold is not None:
            patients = patients[patients % 2 == self.fold]
        rng = np.random.default_rng([self.seed, wid])
        epoch, samples = 0, []
        while self.epochs is None or epoch < self.epochs:
            order = rng.permutation(patients) if self.shuffle else patients
            for p in order[wid::nw]:
                sample = build_dx_sample(arrays, int(p), self.jcfg, self.caps, rng, self.max_pair_tries,
                                         self.use_history)
                if sample is not None:
                    samples.append(sample)
                if len(samples) == self.batch_size:
                    yield collate_dx(samples, arrays, self.row_len, self.meta["value_id"])
                    samples = []
            epoch += 1
        if samples:                             # only a finite run (validation) ends
            yield collate_dx(samples, arrays, self.row_len, self.meta["value_id"])


def collate_dx(samples, arrays, row_len, value_id):
    """Contexts packed as hist_z; only the targets with incident codes go to the teacher (tgt None if none)."""
    ctx, ctx_key = pack_contexts([s["context"] for s in samples], arrays, row_len, value_id, split_history=True)
    pairs = [(i, t) for i, s in enumerate(samples) for t in s["targets"]]
    with_dx = [t for _, t in pairs if t["has_dx"]]
    tgt, tgt_key = pack(with_dx, arrays, row_len, value_id) if with_dx else (None, None)
    return {
        "ctx": ctx, "ctx_key": ctx_key, "tgt": tgt, "tgt_key": tgt_key,
        "has_dx": torch.tensor([t["has_dx"] for _, t in pairs], dtype=torch.bool),
        "pair_ctx": torch.tensor([i for i, _ in pairs]),
        "delta": torch.tensor([t["delta"] for _, t in pairs], dtype=torch.float32),
        "length": torch.tensor([t["length"] for _, t in pairs], dtype=torch.float32),
    }


def fixed_dx_batches(folder, meta, jcfg, dx_sources, max_pair_tries, model, batch_size, n_batches,
                     use_history=True, seed=12345):
    """The same validation batches at every evaluation (fixed seed). use_history=False: same landmarks and
    windows, no history block (no random draw depends on the history)."""
    data = DxBatches(folder, meta, jcfg, dx_sources, max_pair_tries, model, batch_size, seed, shuffle=True,
                     epochs=1, use_history=use_history)
    out = []
    for batch in data:
        out.append(batch)
        if len(out) == n_batches:
            break
    return out
