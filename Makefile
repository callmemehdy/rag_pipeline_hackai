# makefile 7ashak

ENTRY	=	simple_rag.py

run:
	@echo "rag is loading . . ."
	@uv run $(ENTRY)

push:
	@git add . && read -p "enter a commit message: " commit && git commit -m "$$commit" && git push
