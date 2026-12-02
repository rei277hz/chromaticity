"""Direct native Adaptance inverse, fitted over its compact parameter domain.

Coefficients use the ascending centered power basis emitted by
``tools/adaptance_fit:coefficients``. The native HDR comparison admits the
approximation independently of its scene-linear diagnostic error.
"""


NUMERATOR = (
    (0.0660099495931808, 0.07066128992154513, 0.2687849865579282,
     -0.3488768007381593, -0.6742038716866061, 0.043308049927291314,
     0.10476937901821248),
    (0.02390251438198082, -0.06388643063829716, -0.14154542815507368,
     -0.261090286355257, -0.2229834974809911, 0.014130689972232435,
     0.029600663997428445),
    (-0.008515774938789078, -0.04585316979594023, -0.06144744942169156,
     -0.014691321220921427, 0.015085436745979841, -0.010303191231916031,
     -0.016022571832033705),
    (-0.00041059393555684803, 0.003196681764460878, 0.013323298149056154,
     0.005434426939639782, -0.014460213950879375, -0.0033550480832023055,
     0.007164852416304157),
)
DENOMINATOR = (
    (0.05151740740221211, 0.14216236075848815, 0.6939050635090053,
     0.6507862467982515, 1.6143598883678496),
    (0.0422613648255889, 0.07928854181099848, 0.2921013774258958,
     0.21269872642051502, 0.3933620157329094),
    (0.007410699780579233, 0.002700838826614857, -0.027673280367566,
     -0.052389155978450064, -0.0034236111629679655),
)


def _polynomial(graph, coefficients, x, y):
    value = 0.
    for row in reversed(coefficients):
        horizontal = row[-1]
        for coefficient in reversed(row[:-1]):
            horizontal = graph.madd(horizontal, y, coefficient)
        value = graph.madd(value, x, horizontal)
    return value


def rho(graph, b, p):
    x = graph.clamp(graph.madd(3., b, -1.), -1., 1.)
    y = graph.clamp(graph.madd(2., p, -1.), -1., 1.)
    numerator = _polynomial(graph, NUMERATOR, x, y)
    denominator = _polynomial(graph, DENOMINATOR, x, y)
    correction = graph.mul(p, graph.sub(1., p))
    return graph.madd(correction, graph.div(numerator, denominator), 1.)
