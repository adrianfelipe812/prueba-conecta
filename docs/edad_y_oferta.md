# Edad, ciudad y oferta de retención

Revisión posterior a la entrega (2026-12-01). Código: `conecta/experimento_edad.py` y `conecta/oferta.py`.
Evidencia ejecutada: `notebooks/04_edad_y_oferta.ipynb`. Todas las salidas son agregadas.

## Por qué lo revisé

Quedaron dos preguntas abiertas después de entregar:

1. El modelo usa la edad exacta del cliente. Es un dato personal y, si no aporta a la decisión, no tiene sentido
   procesarlo. La Ley 1581 de 2012 pide tratar solo los datos necesarios para la finalidad, y aquí la finalidad es
   decidir a quién llamar.
2. Desde negocio surge una idea natural: si la lista de llamadas estuviera dominada por jóvenes, o por una ciudad,
   se podría diseñar una oferta de retención para ese grupo. Antes de recomendarlo quería ver si los datos lo sostienen.

## 1. ¿Cuánta edad necesita el modelo?

Comparé tres variantes del modelo entregado. Lo único que cambia entre ellas es cómo entra la edad:

| Variante | Edad en el modelo | Variables |
|---|---|---|
| A · edad exacta | años + `flag_edad_invalida` (lo entregado) | 45 |
| B · rango de edad | 18-24, 25-34, 35-44, 45-54, 55-64, 65+, "sin dato" (categórica, one-hot) | 44 |
| C · sin edad | nada | 43 |

El protocolo es el mismo de la selección del modelo:

- ensamble 50/50 de logística L1 y Random Forest, con los mismos hiperparámetros;
- calibración sigmoide fuera de pliegue con GroupKFold(5) por cliente;
- pliegues temporales marzo → junio y marzo + junio → septiembre;
- criterio: % del valor máximo de la regla de contacto.

Como control, `run()` verifica que las probabilidades de la variante A sean idénticas a las de `modelado.entrenar()`.
Así la diferencia entre variantes solo puede venir de la edad.

| Variante | % del máximo (prom.) | junio | septiembre | ROC AUC | PR-AUC | Brier |
|---|---|---|---|---|---|---|
| A · edad exacta | 36,5 % | 29,1 % | 43,9 % | 0,727 | 0,376 | 0,1126 |
| B · rango de edad | 37,3 % | 30,1 % | 44,5 % | 0,727 | 0,379 | 0,1125 |
| C · sin edad | 36,5 % | 28,5 % | 44,4 % | 0,728 | 0,381 | 0,1125 |

Diferencia de valor neto frente a A (bootstrap de 1.000 remuestreos de clientes, IC 95 %):

| Variante | Junio | Septiembre |
|---|---|---|
| B · rango | +0,35 M [−0,27; +1,14] | +0,26 M [−0,53; +0,93] |
| C · sin edad | −0,21 M [−1,09; +0,69] | +0,22 M [−0,48; +0,96] |

Todos los intervalos cruzan el cero, así que las tres variantes empatan. El rango queda arriba en los dos pliegues,
pero no lo leo como mejora de desempeño: es ruido. Lo importante es que **quitar precisión a la edad no cuesta nada**.
Cuadra con lo que ya mostraba el modelo entregado: L1 deja el coeficiente de la edad en cero y en la permutación del
ensamble la edad queda en el puesto 41 de 45.

Las cifras son de la ejecución local (pandas 3.1, scikit-learn 1.9). En Colab el modelo entregado da 44,3 % en
septiembre en lugar de 43,9 %. La comparación entre variantes es válida porque las tres se corrieron en el mismo entorno.

## 2. Riesgo de reidentificación (k-anonimato)

Que una tabla no tenga nombres no la vuelve anónima. Con la edad, la ciudad, el segmento y el plan de una persona,
alguien podría encontrarla si esa combinación es única. Lo medí sobre los 1.558 clientes activos al 31-dic:

| Atributos de perfil | Combinaciones | Tamaño mediano del grupo | Únicos | En grupos < 5 | En grupos < 10 |
|---|---|---|---|---|---|
| edad exacta + ciudad + segmento + plan | 856 | 2 | 32,4 % | 84,9 % | 98,7 % |
| rango de edad + ciudad + segmento + plan | 237 | 12 | 3,7 % | 17,8 % | 44,2 % |
| ciudad + segmento + plan | 46 | 53 | 0,1 % | 0,6 % | 4,5 % |

Pasar a rangos reduce los clientes únicos de un tercio a menos del 4 %. No es anonimización completa: siguen
existiendo grupos pequeños (sobre todo 55-64 y 65+) y el `cliente_id` sigue ahí, así que es una seudonimización más
fuerte. Si estos datos salieran de la empresa, habría que agrupar más (55+) o suprimir las celdas con k < 5.

## 3. ¿Sirven la edad y la ciudad para adaptar la oferta?

### La lista de llamadas se parece a la base

`razon_lista_base` = % del grupo en la lista de llamadas ÷ % del grupo en la base. Si vale 1, el grupo aparece en la
lista en la misma proporción que en la base.

- Rango de edad: entre 0,71 (55-64) y 1,33 (65+). Los extremos son los grupos más pequeños (80 y 18 clientes).
- Ciudad: entre 0,84 (Cali) y 1,13 (Bucaramanga). Bogotá es el 41 % de la lista porque es el 40 % de la base.
- Plataforma: Android 1,45, iOS 0,48 y Web 0,74. Es la única variable de perfil que cambia la composición de la lista.

### Ninguna edad ni ciudad se va más que las demás

La pregunta directa de negocio era cuál edad y cuáles ciudades están más afectadas. Prueba chi-cuadrado grupo × churn
(`oferta.prueba_churn`), con los tres cortes y solo con septiembre. Con los tres cortes un mismo cliente aparece varias
veces, así que ese p es aproximado; septiembre tiene una fila por cliente y sirve de control.

| Variable | Churn más bajo → más alto | p (3 cortes) | p (septiembre) |
|---|---|---|---|
| Ciudad | Bucaramanga 11,1 % → Pereira 16,1 % | 0,36 | 0,10 |
| Rango de edad | 65+ 8,2 % → 18-24 15,2 % | 0,39 | 0,72 |
| Plataforma | iOS 9,6 % → Android 16,5 % | < 0,001 | < 0,001 |

Pereira, Medellín y los jóvenes de 18-24 aparecen arriba, pero la diferencia frente a los demás cabe dentro del azar con
estos tamaños de grupo. En septiembre Pereira llega a 21 %, aunque sigue sin ser concluyente (p = 0,10): es algo para
vigilar en los próximos cortes, no para decidir. La plataforma es la única variable de perfil con una diferencia clara.

### Los motivos de baja no cambian por edad ni por ciudad

Prueba chi-cuadrado de independencia sobre las 956 bajas de 2025 con motivo. Solo entran a la prueba los grupos con al
menos 30 bajas, por el supuesto de frecuencias esperadas mínimas. El tamaño del efecto se mide con la V de Cramér.

| Variable | Grupos | χ² | gl | p | V de Cramér |
|---|---|---|---|---|---|
| Rango de edad | 6 | 25,7 | 30 | 0,69 | 0,07 |
| Ciudad | 6 | 23,1 | 30 | 0,81 | 0,07 |
| Periodo (ene-jul vs. ago-dic) | 2 | 184,0 | 6 | < 0,001 | 0,44 |

Con la edad y la ciudad no hay evidencia de motivos distintos, y el efecto sería despreciable aunque lo hubiera.
Lo que sí mueve los motivos es el momento. Desde agosto, con la versión 5.4.0, los problemas técnicos pasan de 12 %
a 34 % de las bajas y la calidad del servicio de 12 % a 23 %. En el mismo cambio, precio cae de 19 % a 5 % y
facturación de 14 % a 4 %.

### La oferta sale de la señal del cliente, no de su edad

A cada cliente de la lista le asigno una palanca según su señal más accionable (`oferta.palanca`, en orden de prioridad):

| Palanca | Señal | Clientes | % de la lista | Valor esperado |
|---|---|---|---|---|
| 1 · App con fallos | usa la 5.4.0 o tuvo cierres en 30 días | 312 | 59,8 % | 8,8 M |
| 2 · Cobros | tickets de cobro en 90 días o facturas impagas en 3 meses | 86 | 16,5 % | 1,8 M |
| 3 · Precio | queja de precio, aumento del Básico o pidió bajar de plan | 5 | 1,0 % | 0,0 M |
| 4 · Poco uso | uno o ningún login en 30 días | 96 | 18,4 % | 1,5 M |
| 5 · Sin señal concreta | ninguna de las anteriores | 23 | 4,4 % | 0,1 M |

La proporción de la palanca 1 es parecida en todas las edades (entre 57 % y 63 % en los grupos con más de 50 clientes
en la lista). Por ciudad va de 46 % en Pereira a 73 % en Cali.

### Para qué sí sirven la edad y la ciudad

No para el contenido de la oferta, pero sí para operar la campaña. Son pistas, no conclusiones:

- **Volumen:** Bogotá tiene 214 de los 522 clientes a llamar porque concentra la base, no porque se vaya más. Es donde el
  equipo de retención necesita más capacidad.
- **Cali:** es donde más pesa el fallo de la app (73 % de su lista tiene la palanca 1 y el 31 % de sus bajas de 2025 son
  por problemas técnicos). Si el arreglo de la 5.4.0 se libera por etapas, conviene empezar por Cali.
- **Jóvenes en Android:** los de 18-24 tienen la tasa de churn más alta (20,5 %, frente a 13,5 % del total), pero dentro
  de Android la edad no es significativa (p = 0,12). Vale la pena probar con ellos un aviso dentro de la app en lugar de
  una llamada, midiendo con grupo de control, sin darlo por hecho.

## Qué cambio y qué no

- **El modelo entregado y `predicciones.csv` no cambian.** La mejora es de protección de datos, no de desempeño, y
  regenerar las predicciones después de la entrega movería las cifras del MEMO y de la solución.
- **Para la siguiente versión:** reemplazar la edad por `rango_edad` y hacerlo en silver, para que la edad exacta no
  llegue a las capas que se usan para modelar. La función `experimento_edad.rango_edad()` ya define los cortes.
- **Para la oferta:** segmentar por palanca. La edad y la ciudad sirven para elegir el canal y el tono del contacto;
  no para el contenido de la oferta ni para el precio. Dar condiciones económicas distintas solo por edad o ciudad
  puede ser discriminatorio y tendría que revisarlo el área legal.
- La asignación de palancas es una regla simple y transparente, no un modelo. La oferta concreta de cada palanca la
  define negocio, y su efecto se mide con un grupo de control aleatorio.
