# Guida — assistente per insegnanti di sostegno

Guida aiuta un insegnante di sostegno a preparare la spiegazione di un compito per uno studente della primaria o della secondaria di primo grado con difficoltà di apprendimento.

L'insegnante sceglie la classe, fotografa il compito e riceve:

- di cosa si tratta, in poche frasi;
- come spiegarlo passo per passo, con il perché di ogni passaggio;
- supporti consigliati, errori prevedibili e adattamenti possibili;
- domande per verificare che lo studente abbia capito.

Guida non risolve il compito: aiuta a mediarlo. Dopo l'analisi si possono fare domande di approfondimento nella chat.

<img src="docs/schermata.png" alt="Schermata di Guida" width="320">

## Come funziona

- **Frontend:** una pagina HTML (`index.html`), pensata per il telefono. La foto viene ridotta nel browser prima dell'invio.
- **Backend:** FastAPI (`server.py`) con due rotte, `/analyze` e `/chat`, che chiamano l'API di Anthropic (Claude) e restituiscono JSON strutturato.

## Avvio in locale

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=...        # chiave Anthropic
# facoltativo: export ANTHROPIC_MODEL=claude-sonnet-5-5
python server.py                     # http://localhost:8000
```

Le indicazioni di Guida sono un supporto alla preparazione: vanno adattate al PEI/PDP e all'osservazione diretta dello studente.
