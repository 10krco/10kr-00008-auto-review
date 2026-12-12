package ledger

func deposit(amount int) {
	journal.Lock()
	defer journal.Unlock()
	accounts.Lock()
	defer accounts.Unlock()
	balance += amount
	entries++
}
