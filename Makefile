


push:
	@git add . && read -p "enter a commit message: " commit && git commit -m "$$commit" && git push