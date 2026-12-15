package sample

// shortListWant returns the leading logits the next draw reads for these
// options: the short-list top-k while the draw can run on the head, 1 when
// greedy reading can, or 0 when the draw needs every logit (dense
// sampling, penalties, logprobs, or a top-k above the head 64-entry
// window). ShortListK uses it.
func (o Options) shortListWant() int {
	if o.usesHistory() || o.Logprobs || o.TopLogprobs > 0 {
		return 0
	}
	if o.Temperature <= 0 {
		return 1
	}
	if o.TopK <= 0 || o.TopK > 64 {
		return 0
	}
	return o.TopK
}

// ShortListK returns the k for which every seqID's next draw reads only
// each row's k largest logits, or 0 when one of them reads more: dense
// sampling, repeat or presence penalties, logprobs, or k above 64.
func (s *Sampler) ShortListK(seqIDs ...int) int {
	k := 0
	for _, id := range seqIDs {
		want := s.mustSlot("ShortListK", id).opts.shortListWant()
		if want == 0 {
			return 0
		}
		k = max(k, want)
	}
	return k
}
