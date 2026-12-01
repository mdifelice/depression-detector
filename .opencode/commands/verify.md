---
description: Ejecutar la verificación estándar
agent: qa
---

Ejecutá la verificación estándar definida en `AGENTS.md` y reportá resultados:

!`npm --prefix frontend run lint`
!`npm --prefix frontend run build`
!`python3 -m compileall -q backend`

Si el cambio tocó la UI, `AGENTS.md` exige además un smoke-test manual en navegador de las pantallas afectadas. Reportalo como pendiente si no se ejecutó.
