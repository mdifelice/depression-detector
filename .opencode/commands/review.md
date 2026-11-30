---
description: Revisar los cambios con el checklist del equipo
agent: reviewer
---

Revisá los cambios actuales contra `AGENTS.md` y `CONTRIBUTING.md`:

!`git status --short && git diff --stat && git diff && git diff --cached`

Incluí también los archivos sin versionar que aparecen en `git status --short`: leelos directamente, porque `git diff` no los muestra. Reportá hallazgos por severidad con `archivo:línea`. No edites nada.
