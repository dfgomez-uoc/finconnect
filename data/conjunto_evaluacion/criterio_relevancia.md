# Criterio de relevancia para FinConnect

Version: 1.0
Fecha: 2026-02-20

## Escala de relevancia (0-3)

- 0: No relevante. No hay relacion material con empresas/sectores/paises de la cartera.
- 1: Tangencial. Mencion general del sector o contexto macro sin impacto claro.
- 2: Relevante. Impacta directa o indirectamente a una empresa de la cartera o su cadena de valor.
- 3: Muy relevante. Impacto directo y accionable sobre empresa(s) de cartera (resultados, guidance, litigio, sancion, M&A, disrupcion critica de suministro, regulacion especifica).

## Reglas operativas

- Si una noticia habla de proveedor clave de una empresa en cartera: minimo 2.
- Si habla de competidor principal con evento material (earnings, product launch, litigio): minimo 2.
- Si la noticia trata sobre regulacion pais/region donde opera la empresa y el efecto es claro: 2 o 3.
- Si solo menciona mercado global sin aterrizar en entidades relacionadas: 0 o 1.

## Desempate

Cuando haya duda entre dos niveles, asignar el menor y dejar una nota breve en `justificacion`.

## Formato sugerido de anotacion

```json
{
  "noticia_id": "source:2026-02-20:abc123",
  "relevancia": 2,
  "justificacion": "Afecta a proveedor directo de una empresa de la cartera"
}
```
