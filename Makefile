# Esperimento completo: tutte le strategie × SEEDS seed, nei regimi full e low,
# poi metriche e test statistici (report in runs/<regime>/report.txt).
#
#   make sweep              # tutto: training + analisi, entrambi i regimi
#   make sweep SEEDS=5      # meno seed, finisce prima
#   make sweep-full         # solo regime full (training + analisi)
#   make analyze            # solo analisi dei checkpoint già presenti
#   make sweep NICE=        # senza priorità bassa
#
# Interrompibile in qualsiasi momento (Ctrl-C): rilanciando, i run già
# completati vengono saltati. Non usare make -j: i run si contendono la GPU.

PY    ?= $(if $(wildcard humari/bin/python),humari/bin/python,python)
SEEDS ?= 8
NICE  ?= nice -n 19
.PHONY: sweep analyze sweep-full sweep-low train-full train-low analyze-full analyze-low

sweep: sweep-full sweep-low

analyze: analyze-full analyze-low

sweep-full: train-full
	$(MAKE) analyze-full

sweep-low: train-low
	$(MAKE) analyze-low

train-full train-low:
	$(NICE) $(PY) -u sweep.py run --regime $(@:train-%=%) --seeds $(SEEDS)

analyze-full analyze-low:
	$(NICE) $(PY) -u sweep.py analyze --regime $(@:analyze-%=%)
