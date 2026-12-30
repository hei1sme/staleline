from staleline.demo import main


def test_the_bundled_streams_end_as_the_readme_says(capsys):
    main()
    camera, attack, device = capsys.readouterr().out.split("(the change happens after")[1:4]
    assert "new threshold" in camera
    assert "Keep the threshold" in attack and "new threshold" not in attack.replace("no new threshold", "")
    assert "no new threshold" in device
