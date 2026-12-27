package tokenizer

const (
	contractions       = "'s|'t|'re|'ve|'m|'ll|'d"
	foldedContractions = "(?i:" + contractions + ")"
	tekkenNumbers      = `\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}`
)
