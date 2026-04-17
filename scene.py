from manim import *


class GeneratedScene(Scene):
    def construct(self):
        # BEAT 0 | 5.0s
        # Setup the coordinate system and function
        axes = Axes(
            x_range=[0, 7, 1],
            y_range=[0, 5, 1],
            x_length=10,
            y_length=6,
            axis_config={"include_tip": True},
        )
        x_label = axes.get_x_axis_label(r"x")
        y_label = axes.get_y_axis_label(r"y")

        # Define a smooth continuous function (parabola)
        graph = axes.plot(lambda x: 0.1 * (x - 1) ** 2 + 1, x_range=[0, 6], color=BLUE)
        f_label = MathTex(r"f(x)").next_to(graph, UP).shift(LEFT * 2)

        self.play(
            Create(axes),
            Write(VGroup(x_label, y_label)),
            Create(graph),
            Write(f_label),
            run_time=2,
        )
        self.wait(3.0)

        # BEAT 1 | 4.0s
        # Define the interval [a, b] and show the area
        a, b = 1, 5
        area = axes.get_area(graph, x_range=[a, b], color=YELLOW, opacity=0.3)

        line_a = axes.get_vertical_line(
            axes.c2p(a, graph.underlying_function(a)), color=WHITE
        )
        line_b = axes.get_vertical_line(
            axes.c2p(b, graph.underlying_function(b)), color=WHITE
        )

        label_a = MathTex(r"a").next_to(axes.c2p(a, 0), DOWN)
        label_b = MathTex(r"b").next_to(axes.c2p(b, 0), DOWN)

        self.play(
            Create(line_a),
            Create(line_b),
            FadeIn(area),
            Write(label_a),
            Write(label_b),
            run_time=2,
        )
        self.wait(2.0)

        # BEAT 2 | 5.0s
        # Show Riemann sum approximation (rectangles)
        rects = axes.get_riemann_rectangles(
            graph,
            x_range=[a, b],
            dx=0.5,
            color=GREEN,
            fill_opacity=0.5,
            stroke_width=0.5,
        )

        approximation_text = (
            Text("Approximation", font_size=24, color=GREEN).to_corner(UL).shift(DOWN)
        )

        self.play(FadeOut(area), Create(rects), Write(approximation_text), run_time=2)
        self.wait(3.0)

        # BEAT 3 | 4.0s
        # Transition to the integral notation
        integral_formula = (
            MathTex(r"Area = \\int_{a}^{b} f(x) \\, dx", color=YELLOW)
            .to_corner(UR)
            .shift(LEFT * 0.5)
        )

        self.play(
            FadeOut(rects),
            FadeOut(approximation_text),
            FadeIn(area),
            Write(integral_formula),
            run_time=2,
        )
        self.wait(2.0)

        # Final wait for clean ending
        self.wait(1)


# BEAT 0 | 5.0s
# BEAT 1 | 4.0s
# BEAT 2 | 5.0s
# BEAT 3 | 4.0s
