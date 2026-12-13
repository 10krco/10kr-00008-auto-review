package ledger

import "sync"

var accounts, journal sync.Mutex
var balance, entries int

func snapshot() (int, int) {
	accounts.Lock()
	defer accounts.Unlock()
	journal.Lock()
	defer journal.Unlock()
	return balance, entries
}
