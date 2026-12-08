# Plan

Vamos a ver si compensa entrenar al agente primero en mapas fáciles de Frozen Lake antes de meterlo en el difícil. La gracia está en contar también los pasos que gasta en los fáciles, porque si aprende el difícil antes pero se ha pasado medio entrenamiento en los fáciles, igual no ha ganado nada. El profe ya nos dijo en el correo que a veces el curriculum solo hace el entrenamiento más pesado, y que si nos sale eso también vale.

## Lo que queremos saber

Lo principal es si el curriculum aprende el jefe final con menos pasos en total que entrenar directamente en él desde el principio. Para nosotros "aprender" es llegar a ganar el 80 % de lo máximo que se puede ganar en ese mapa, porque con resbalón ni el agente perfecto gana siempre.

Además queremos ver tres cosas más. La primera, si compensa más cuanto más difícil es el jefe final, y a partir de qué dificultad empieza a compensar, porque en un mapa pequeño sin agujeros seguramente el agente sin curriculum aprende rápido y los niveles fáciles son pasos tirados. La segunda, de dónde sale la ganancia: si es porque el agente se lleva su tabla Q de un nivel a otro o porque va de fácil a difícil. Esto lo vemos borrando la tabla en cada cambio de nivel y poniendo los niveles en orden inverso, y si con eso sigue ganando igual es que la ganancia viene de otra cosa. La tercera, si sale igual con otros hiperparámetros, porque el profe insistió en clase en que la comparación sea justa.

Aparte miramos si subir de nivel cuando el agente ya lo hace bien va mejor que subir cada cierto número de partidas, pero ahí no apostamos por nada.

## Cómo está montado

Usamos el FrozenLake de Gymnasium con mapas que generamos nosotros a partir de las cuatro cosas que pidió el profe: el tamaño, cuánto resbala, el porcentaje de agujeros y la distancia de la salida a la meta. La meta va siempre abajo a la derecha. El resbalón se cambia con el `success_rate` de Gymnasium, que es la probabilidad de ir a donde quieres (con 1 no resbala nada y con 1/3 es el resbaladizo de toda la vida).

Los niveles van metiendo una cosa cada vez, como dijo el profe en clase. Primero un mapa pequeño sin agujeros ni resbalón, luego uno grande, luego grande con agujeros y al final grande con agujeros y resbalón, que es el jefe final. Todos salen del mapa del jefe final: el tercero es ese mapa sin resbalar, el segundo el mismo sin agujeros y el primero su esquina de 4x4, así que de un nivel a otro casi solo cambia lo que se añade (en 6 de las 30 semillas el segundo empieza en otra casilla que el jefe, se explica en E2). Los agujeros van antes que el resbalón porque un mapa que resbala pero no tiene agujeros casi no enseña nada, no se puede perder, solo tardar mas. Igualmente probamos los dos órdenes.

El profe pidió dos cosas en el correo. La primera es una representación del estado que sirva para mapas de distinto tamaño, porque con el número de casilla la casilla 5 de un 4x4 no tiene nada que ver con la 5 de un 8x8 y la tabla no se puede pasar de un mapa a otro. Probamos cuatro formas de verlo (el número de casilla, cuánto falta hasta la meta, lo mismo más lo que hay en las 4 casillas de al lado, y solo lo de alrededor) y nos quedamos con la que mejor pasa de mapas pequeños a grandes (`meta` y `meta_vecinos` salen casi igual, y elegimos `meta` porque es más sencilla). La segunda es una fórmula de dificultad con esas cuatro cosas. Para sacarla entrenamos al agente sin curriculum en muchos mapas, miramos cuánto tarda en cada uno y ajustamos una fórmula que lo prediga, y luego la comprobamos con mapas nuevos.

El agente es Q-learning con tabla, y explora con un epsilon fijo todo el rato. Si el epsilon fuera bajando con los pasos, el curriculum llegaría al jefe final explorando ya muy poco y el agente sin curriculum no, y la comparación dependería de eso. El alfa y el epsilon los elegimos para que el agente sin curriculum vaya lo mejor posible, y usamos esos mismos en todo. Así, si alguien sale con ventaja, es el agente sin curriculum.

Probamos tres curricula y cinco controles, todos con el mismo número de pasos:

- estático, que cambia de nivel cada cierto número de partidas;
- adaptativo, que cambia cuando el agente ya lo hace bien (mirándolo sin explorar);
- Teacher-Student, que va eligiendo el nivel en el que el agente está mejorando más deprisa;
- sin curriculum, todo en el jefe final, que es contra lo que comparamos;
- sin curriculum y optimista, o sea, con la tabla empezando con valores altos, para que explore todo y encuentre antes la meta;
- estático sin transferencia, borrando la tabla en cada cambio de nivel;
- estático en orden inverso, del jefe final al nivel fácil y vuelta al jefe final hasta acabar;
- niveles al azar, uno distinto en cada partida.

Para medir, cada pocos pasos calculamos con el modelo del entorno la probabilidad exacta de que el agente gane el jefe final sin explorar. Así no hay ruido y medir no gasta pasos. De ahí salen las cuatro métricas del survey: lo bien que lo hace nada más llegar al jefe final (jumpstart), cuántos pasos tarda en llegar al 80 %, cómo acaba y el área bajo la curva. Cada una la damos contando todos los pasos y contando solo los del jefe final. Cada cosa se repite con 30 semillas, cada una con mapas distintos, y solo decimos que una forma de entrenar gana a otra si sus intervalos del 95 % no se tocan.

## Experimentos

Cada uno tiene su notebook. E0, E1 y E2 están hechos, y en E3, E4, E5 y E6 solo está qué hay que mirar y con qué valores de `config.py`, lo demás lo montáis vosotros.

- E0. Comprobar que el entorno hace lo que creemos y sacar la fórmula de dificultad (Gabriel)
- E1. Elegir el alfa y el epsilon sin curriculum (Gabriel)
- E2. Probar las cuatro representaciones y quedarnos con una (Gabriel)
- E3. Los tres curricula y los cinco controles en un jefe final difícil. Es el experimento principal
- E4. Sin curriculum contra curriculum estático con jefes finales cada vez más difíciles, para ver a partir de dónde compensa
- E5. Mover los hiperparámetros de uno en uno y ver si el curriculum sigue ganando
- E6. Meter los agujeros antes que el resbalón y al revés

## Antes de lanzar E3 a E6

Lo que ha salido de E0 a E2 y os afecta (los detalles estan en cada notebook):

- No toquéis los valores de `config.py`. Si cambia el alfa, el epsilon, la representación o algo de los mapas, lo de E0 a E2 deja de valer y habría que relanzarlo. En E5 cada ajuste se cambia en el trabajo (`alfa=0.2`), no en `config.py`.
- El jefe final de E3, E5 y E6 es un 9x9 con un 20 % de agujeros, la salida a 16 casillas de la meta y `success_rate` 0,8 (el quinto de `JEFES_E4`). Lo elegimos porque sin curriculum lo aprende unas 6 de cada 10 veces (6 de 10 mapas en E0 y 19 de 30 en E3), así que hay sitio para que el curriculum gane o pierda. Contad con que en bastantes semillas sin curriculum no llegue al umbral. Ahí lo que cuenta es cuántas llegan y la recompensa total, no solo los pasos.
- La representación es `meta`, o sea cuántas filas y columnas le faltan hasta la meta. No ve los agujeros, y en los niveles el segundo no tiene y el tercero sí. En E3 mirad en la curva si baja de golpe al pasar al tercero. Del tercero al jefe no debería pasar nada raro, porque es el mismo mapa con los agujeros en el mismo sitio. En E6, con el otro orden, los agujeros no salen hasta el jefe final.
- En E2 el jumpstart salió bajo (0,11) porque el mapa grande tenía salidas más lejos de la meta que nada de lo que el agente había visto antes. Aquí el segundo nivel ya está a 16 casillas como el jefe, así que seguramente no pase, pero no lo hemos comprobado.
- El estático casi no gasta pasos en los fáciles. Con 300 partidas por nivel, en la semilla 0 llega al jefe final en el paso 18 140 de 1.000.000. Las partidas por nivel, el umbral para subir y lo de Teacher-Student están puestos a ojo, y para eso está E5.
- En E4 los dos jefes más difíciles casi nunca se aprenden sin curriculum (1 de 10 y 0 de 10 en E0), así que ahí el ahorro en pasos no se puede calcular y hay que tirar de cuántas llegan y de la recompensa total. Para ordenar los jefes por dificultad está la fórmula (`dificultad`, en `mapas.py`), pero en los difíciles se queda corta: en el jefe de E3 dice unos 98 000 pasos y los mapas que sí aprende tardan unos 694 000. En F5 usadla para ordenar, no como pasos de verdad.
- Para F7 hace falta lanzar con `guardar_tabla=True`, que devuelve la tabla al llegar al jefe (`tabla_llegada`). Con `meta` la tabla va por filas y no por casillas, así que cada casilla se pasa a su fila con `filas`, que también lo devuelve `entrenar`.
- Cada entrenamiento de 1.000.000 de pasos tarda unos 10 s en mi portátil y `lanzar` hace varios a la vez (todos los núcleos menos dos), así que E3 son unos pocos minutos. Antes de lanzar uno entero, probadlo con 2 semillas y 50 000 pasos.
- Las figuras se hacen con `graficas.py`, que ya tiene el color y el nombre de cada forma de entrenar, y se guardan con `guardar(fig, 'F4_principal')`, con su número y un nombre corto como F1 a F3 (F5_barrido, F6_sensibilidad y F7_valores). Lo que lleva cada una está en la memoria, en su hueco, y ese hueco ya dice el nombre del archivo.

## Quién hace qué

Yo he dejado la memoria montada en la plantilla nueva de Typst, con cada apartado marcado con lo que lleva, y he hecho la base, o sea el repo limpio, todo el código común y los notebooks de E0 a E2 montados. También he hecho E0, E1 y E2, y con lo que ha salido está relleno `config.py` (los niveles, el presupuesto de pasos, el alfa, el epsilon, la representación y los jefes finales de E4). Así que Susana y Álvaro ya os podéis repartir E3, E4, E5 y E6 como queráis y lanzarlos. Cada uno hace sus figuras, escribe su parte de la memoria y la cuenta en la presentación.

## La memoria

Lo de Susana se queda como está (intro, fundamentos y trabajo relacionado). Detrás van las preguntas e hipótesis, la metodología, los resultados con un apartado por experimento, la discusión y las conclusiones. Salen unas 9 páginas más las referencias, y la mayor parte del espacio es para los resultados, que llevan casi todas las figuras. Cada uno escribe lo de sus experimentos, y el resumen, las hipótesis, la discusión y las conclusiones los hacemos entre los tres. La bibliografía ya está cerrada, asi que no hace falta buscar más artículos.

## Normas del repo

- Todo en `main`, sin ramas
- Las funciones van en los `.py` y los notebooks las importan, no se copian
- Los números salen de `config.py`, no se ponen a mano en un notebook
- Los resultados se guardan en `resultados/` y las figuras en `figuras/`
- Todo en castellano

## Fechas

El 16 de diciembre a las 19:30 presentamos, y para entonces tiene que estar todo hecho: experimentos, resultados y figuras. La memoria se entrega el 10 de enero a las 23:59, y entre una fecha y otra solo queda escribirla y repasarla.

## Para ir tachando

- [x] Memoria en la plantilla nueva de Typst y `refs.bib` limpio (Gabriel)
- [x] Repo limpio, código común y notebooks de E0 a E2 montados (Gabriel)
- [x] E0, E1 y E2, y `config.py` con los valores (Gabriel)
- [x] Hipótesis, 5.1, 5.2, 5.3, 5.6, 6.1 y 6.2 de la memoria, ya en typst.app (Gabriel)
- [x] Niveles sacados del mapa del jefe final, como dijo Susana, y E2 relanzado con ellos (Gabriel)
- [x] E3, E4, E5 y E6 con sus figuras (Susana y Álvaro)
- [x] 5.4, 5.5, 5.7, 6.3, 6.4 y 6.5 de la memoria, con F6 y las tablas de E5 y E6 en el apéndice (Susana y Álvaro)
- [x] La frase del resultado principal en el resumen (los tres)
- [ ] Discusión y conclusiones (los tres)
- [ ] Lo que queda suelto de la memoria, en la lista de abajo (los tres)
- [ ] Estructurar bien la memoria y dejarla bonita: que cada figura y tabla caiga cerca de donde se cita y sin huecos en blanco, que no se pase de las 9 páginas más referencias, recortar donde sobre y que el formato sea igual en todos los apartados (los tres)
- [ ] Hacer la presentación de clase y ensayarla, para el 16 de diciembre (los tres)
- [ ] Revisar los notebooks de E0 a E6: que se ejecuten de principio a fin sin errores, que no quede ninguna celda de «lo que hay que mirar» y que lo que dicen cuadre con la memoria (los tres)
- [ ] Repasar la memoria entera y entregarla (los tres)

## Lo que queda de la memoria

Lo que todavía tiene un `#pendiente[` en typst. Antes de entregar no puede quedar ninguno (se busca `pendiente[` en todos los archivos).

- **Discusión** (`07-discusion.typ`, unas 0,8 páginas). Hipótesis por hipótesis, de H1 a H4, con las limitaciones. La idea principal es que la ventaja del curriculum no viene de llegar al jefe sabiendo ganar, sino de no empezar con la tabla vacía (E6), y que el optimista consigue lo mismo. Explorar más al azar no sirve (subir epsilon no ayuda al sin curriculum en E5); lo que sirve es explorar con rumbo, por la tabla transferida o por la optimista. Las cifras están en el «En resumen» de E3 a E6.
- **Conclusiones** (`08-conclusiones.typ`, unas 0,3 páginas). La respuesta al título en tres frases y el trabajo futuro (DQN, reutilización de políticas y ver si el curriculum aporta algo más que el optimista cuando no se puede inicializar todo optimista).
- **Introducción** (`01-introduccion.typ`). Decidir si se quita la primera referencia, el libro de la asignatura, como dice la nota.
- **Apéndice** (`09-apendice.typ`). Los mapas de ejemplo de cada nivel, que todavía no tienen dueño.
- **Metodología** (`05-metodologia.typ`). Quitar la nota del principio sobre la extensión (1,75 páginas) cuando esté claro que cabe.
- **Párrafo de la Figura 5 en 6.3.** Si no se ha hecho ya, hablar con Gabriel de la frase que matiza «todo lo que sabe al llegar al jefe lo aprende en el nivel con agujeros» con lo que salió en E6.
