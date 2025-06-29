from plot_figure01_disc_query_boxplot import main as main1
from plot_figure02_disc_query_grid import main as main2
from plot_figure03_gen_query_winrate import main as main3
from plot_figure04_gen_query_top20_rating import main as main4
from plot_figure05_validation_piechart import main as main5
from plot_figure06_demographics import main as main6


if __name__ == "__main__":
    plot_names = [
        "Figure 1",
        "Figure 2",
        "Figure 3",
        "Figure 4",
        "Figure 5",
        "(Appendix) Figure 6",
    ]

    plot_funcs = [main1, main2, main3, main4, main5, main6]

    for plot_name, plot_func in zip(plot_names, plot_funcs):
        try:
            plot_func()
        except Exception as e:
            print(f"Failed to generate {plot_name}: {e}")
        else:
            print(f"Generated {plot_name}")
