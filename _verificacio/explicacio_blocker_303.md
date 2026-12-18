# Por qué la 303 tiene el BLOCKER `CAL_DELAY_IMPLAUSIBLE`

Sí: si los relojes están desincronizados, el DOC y el 254 pueden estar a muchos
minutos uno del otro. Pero el bloqueo no mira esa diferencia. Mira lo que queda
después de haber aplicado el delay.

## 1. El delay absorbe el desfase de los relojes

Al cortar la traza DOC de cada inyección, la Suite ya resta el delay por horas.
Ese delay incluye el desfase entre el reloj del HPLC y el del TOC; en la 303 es
−7,36 min. Después de restarlo, el pico DOC del KHP debería quedar casi encima
del de 254. El bloqueo mide esa diferencia residual (`shift_direct`) y salta si
en columna pasa de 3 min.

## 2. En la 303 ese residuo es pequeño, no de 15 min

Con el KHP medido, el delay es −6,52. La diferencia con el delay por horas es de
0,84 min, y con −6,52 el pico DOC del KHP cae en el minuto 21,02, justo donde
está el de 254.

## 3. El +15,22 viene de alinear el pico equivocado

La calibración calcula `shift_direct` buscando el máximo de la traza DOC. En el
KHP2 R2 de la 303 el máximo no es el KHP, sino un pico de 6.480 que sale unos
3,5 min después de la inyección. Para llevar ese pico al minuto 21 hace falta
desplazarlo unos 15 min, y eso es lo que da.

## 4. El bloqueo acierta, pero su mensaje confunde

Dice «error de importación o de MasterFile». En la 303 la importación y el delay
están bien. Lo que falla es el cálculo del desplazamiento, que coge el máximo sin
comprobar que sea el KHP. Si el delay de horas estuviera mal (por ejemplo, un
0-INFO incorrecto), el residuo sí sería real, y entonces el mensaje del bloqueo
sería correcto.

## 5. Qué propongo

La solución de fondo es calcular el desplazamiento a partir del delay medido con
el KHP, que en la 303 daría 0,84 min, en lugar de buscar el máximo. Es justo lo
que prevé el plan del continuo único: un solo desplazamiento por secuencia,
medido con KHP frente a 254.

Mientras tanto, se podría cambiar el texto del bloqueo para que diga qué pico ha
alineado y a qué minuto estaba. Toca la alineación, así que solo lo haría con los
tests de referencia.

**Pregunta:** ¿lo hago así, o prefieres esperar al continuo único?
